//! ARC's question head: decoder layers 12 to 23 on top of the trunk's, and a
//! pointer from the question to each of its options.
//!
//! ```text
//! hidden  = final norm of layer 23's output (the trunk's own norm weight)
//! query   = hidden at the last token
//! options = hidden at each option line's last token
//! logits  = (k(options) @ q(query)) / sqrt(256) * exp(log_scale)
//! p       = softmax(logits / T)     T by the question's kind
//! ```
//!
//! The formula is the one `question_head/qh4in-full-e3/manifest.json` states
//! (`docs/design/arc-forward.md`, "The question head"). There are no published
//! goldens for this head: rustile is checked against a Python reference of the
//! same formula, which does not show that the formula gives Rayline's answers.
//!
//! The matrix work runs on the device in F32; the dot products, the scale and
//! the softmax are on the host in F64. Rendering a request into token ids is
//! not part of rustile: the caller passes the ids and each option's offset.

use std::ops::RangeInclusive;
use std::sync::Arc;

use cutile::api;
use cutile::prelude::*;
use tiermem::{Manager, TensorId};
use tilekernels::{gather, linear};
use weights::Element;
use weights::arc::{ArcWeights, POINTER};

use crate::rope::Rope;
use crate::trunk::{Embedding, check_ids, embedding, final_norm, layer_with, lower};
use crate::{DEPTH, HIDDEN, LAYERS, ModelError, weight};

/// The width of the pointer head: the rows of `q.weight` and `k.weight`.
const WIDTH: usize = 256;

/// What a question asks of its options. It sets how many there may be and the
/// softmax's temperature.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuestionKind {
    /// Yes or no: exactly 2 options.
    Noul,
    /// One of the options: 1 to 64 of them.
    Choice,
    /// A level on a scale, the options being the levels from low to high: 1 to
    /// 10 of them.
    Score,
}

impl QuestionKind {
    fn name(self) -> &'static str {
        match self {
            QuestionKind::Noul => "noul",
            QuestionKind::Choice => "choice",
            QuestionKind::Score => "score",
        }
    }

    /// How many options a question of this kind has (`manifest.json`, `caps`).
    fn options(self) -> RangeInclusive<usize> {
        match self {
            QuestionKind::Noul => 2..=2,
            QuestionKind::Choice => 1..=64,
            QuestionKind::Score => 1..=10,
        }
    }

    /// The softmax's temperature (`manifest.json`, `calibration`).
    fn temperature(self) -> f64 {
        match self {
            QuestionKind::Noul => 1.20193,
            QuestionKind::Choice => 1.03859,
            QuestionKind::Score => 1.8292,
        }
    }
}

/// One question about a conversation, already rendered and tokenized.
#[derive(Debug, Clone, Copy)]
pub struct Question<'a> {
    /// The conversation's token ids followed by the question's, up to
    /// [`crate::MAX_TOKENS`] together.
    pub ids: &'a [i32],
    /// For each option the offset in `ids` of its line's last token. Strictly
    /// increasing, and before the last token.
    pub options: &'a [usize],
    pub kind: QuestionKind,
}

/// The head's answer, one entry per option in the question's order.
#[derive(Debug, Clone, PartialEq)]
pub struct Answer {
    pub logits: Vec<f64>,
    /// The softmax of the logits at the kind's temperature.
    pub probabilities: Vec<f64>,
}

/// Answers `q`: the embedding, all 24 decoder layers, the final norm and the
/// pointer head.
///
/// Works as [`crate::trunk`] does with the manager: it declares the order it
/// will ask for the weights in ([`Manager::expect_accesses`]), then makes each
/// stage's weights resident as it gets to it. The access plan is the pass's
/// own. Once the question has passed its checks, and the embedding table, the
/// norm and the pointer's tensors have been found, a plan declared before the
/// call is discarded, and none is left behind, also when the pass fails. A call
/// refused before that ([`ModelError::Input`] or [`ModelError::Missing`])
/// leaves the caller's plan as it was, as `trunk` does.
///
/// A question that does not fit its kind or the model is
/// [`ModelError::Input`], and nothing is launched.
pub fn question(
    mgr: &mut Manager,
    arc: &ArcWeights,
    q: &Question<'_>,
) -> Result<Answer, ModelError> {
    question_with(mgr, arc, q, Embedding::Device)
}

/// [`question`] with the embedding rows taken from `from`. With
/// [`Embedding::HostRows`] the table is left out of the access plan, and the
/// budget only has to hold the largest layer.
pub fn question_with(
    mgr: &mut Manager,
    arc: &ArcWeights,
    q: &Question<'_>,
    from: Embedding,
) -> Result<Answer, ModelError> {
    check_question(q)?;
    let table = embedding(arc)?;
    let norm = weight(arc, "norm.weight")?;
    let pointer = pointer_ids(arc)?;
    let mut order: Vec<TensorId> = Vec::new();
    if from == Embedding::Device {
        order.push(table);
    }
    order.extend((0..DEPTH).flat_map(|i| arc.layer(i)));
    order.push(norm);
    order.extend(pointer.all());
    mgr.clear_expected();
    mgr.expect_accesses(&order)?;
    let out = forward(mgr, arc, q, norm, &pointer, from);
    mgr.clear_expected();
    out
}

/// The stages of [`question`], in the order it declares them.
fn forward(
    mgr: &mut Manager,
    arc: &ArcWeights,
    q: &Question<'_>,
    norm: TensorId,
    pointer: &PointerIds,
    from: Embedding,
) -> Result<Answer, ModelError> {
    // One set of tables for every full attention layer of the pass.
    let rope = Rope::new(q.ids.len())?;
    let mut x = lower(mgr, arc, q.ids, &rope, from)?;
    for i in LAYERS..DEPTH {
        x = layer_with(mgr, arc, i, &x, Some(&rope))?;
    }
    let hidden = final_norm(mgr, norm, &x)?;

    mgr.ensure_resident(&pointer.all())?;
    let query = gather(&hidden, &rows(&[q.ids.len() - 1])?)?;
    let options = gather(&hidden, &rows(q.options)?)?;
    let query = linear(&query, mgr.tensor::<f32>(pointer.q)?, None)?;
    let keys = linear(&options, mgr.tensor::<f32>(pointer.k)?, None)?;
    let log_scale = host(mgr.tensor::<f32>(pointer.log_scale)?)?[0];
    Ok(answer(
        &host(&query)?,
        &host(&keys)?,
        log_scale,
        q.kind.temperature(),
    ))
}

/// Row numbers as `gather` takes them. [`check_question`] has bounded them by
/// [`crate::MAX_TOKENS`].
fn rows(rows: &[usize]) -> Result<Tensor<i32>, ModelError> {
    let ids: Vec<i32> = rows.iter().map(|&row| row as i32).collect();
    Ok(api::copy_host_vec_to_device(&Arc::new(ids))
        .sync()?
        .reshape(&[rows.len()])?)
}

fn host(t: &Tensor<f32>) -> Result<Vec<f32>, ModelError> {
    Ok(t.dup().to_host_vec().sync()?)
}

/// Checks everything about `q` that can be wrong, before anything is launched.
fn check_question(q: &Question<'_>) -> Result<(), ModelError> {
    check_ids(q.ids)?;
    let (kind, found) = (q.kind, q.options.len());
    let allowed = kind.options();
    if !allowed.contains(&found) {
        let (name, low, high) = (kind.name(), allowed.start(), allowed.end());
        let wanted = if low == high {
            format!("exactly {low}")
        } else {
            format!("{low} to {high}")
        };
        return Err(ModelError::Input(format!(
            "a {name} question has {wanted} options, not {found}"
        )));
    }
    if let Some(pair) = q.options.windows(2).find(|pair| pair[0] >= pair[1]) {
        return Err(ModelError::Input(format!(
            "option offsets must be strictly increasing, not {} then {}",
            pair[0], pair[1]
        )));
    }
    // check_ids refused an empty sequence.
    let last = q.ids.len() - 1;
    match q.options.iter().find(|&&offset| offset >= last) {
        Some(offset) => Err(ModelError::Input(format!(
            "option offset {offset} is not before the last token, {last}"
        ))),
        None => Ok(()),
    }
}

/// The pointer head's three tensors.
#[derive(Debug, Clone, Copy)]
struct PointerIds {
    q: TensorId,
    k: TensorId,
    log_scale: TensorId,
}

impl PointerIds {
    fn all(&self) -> [TensorId; 3] {
        [self.q, self.k, self.log_scale]
    }
}

/// The pointer's ids, after checking each tensor's type and shape. A tensor
/// that is absent, or has no id, is [`ModelError::Missing`]; one of another
/// type or shape is [`ModelError::Input`].
fn pointer_ids(arc: &ArcWeights) -> Result<PointerIds, ModelError> {
    let checked = |name: &str, shape: &[usize]| {
        let t = arc
            .find(POINTER, name)
            .ok_or_else(|| ModelError::Missing(name.to_string()))?;
        if t.element != Element::F32 || t.shape != shape {
            return Err(ModelError::Input(format!(
                "{name} is {:?} {:?}, the pointer head needs F32 {shape:?}",
                t.element, t.shape
            )));
        }
        Ok(t)
    };
    // All three are checked before any id is asked for.
    let [q, k, log_scale] = [
        checked("q.weight", &[WIDTH, HIDDEN])?,
        checked("k.weight", &[WIDTH, HIDDEN])?,
        checked("log_scale", &[])?,
    ]
    .map(|t| t.id.ok_or_else(|| ModelError::Missing(t.name.clone())));
    Ok(PointerIds {
        q: q?,
        k: k?,
        log_scale: log_scale?,
    })
}

/// The pointer head's arithmetic on the host, in F64: `query` is `q(query)`,
/// `[width]`, and `keys` is `k(options)`, `[options, width]`. Then the dot
/// products over `sqrt(width)` times `exp(log_scale)`, and their softmax at
/// `temperature`.
fn answer(query: &[f32], keys: &[f32], log_scale: f32, temperature: f64) -> Answer {
    let width = query.len();
    let scale = f64::from(log_scale).exp() / (width as f64).sqrt();
    let logits: Vec<f64> = keys
        .chunks_exact(width)
        .map(|key| {
            let dot: f64 = key
                .iter()
                .zip(query)
                .map(|(&k, &q)| f64::from(k) * f64::from(q))
                .sum();
            dot * scale
        })
        .collect();
    // Softmax with the largest taken out, so that exp cannot overflow. A NaN
    // logit stays in the sum, so every probability becomes NaN.
    let largest = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let weights: Vec<f64> = logits
        .iter()
        .map(|&logit| ((logit - largest) / temperature).exp())
        .collect();
    let total: f64 = weights.iter().sum();
    Answer {
        probabilities: weights.iter().map(|w| w / total).collect(),
        logits,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{MAX_TOKENS, VOCABULARY};
    use tiermem::{Config, Policy};
    use weights::LoadedTensor;
    use weights::arc::EMBEDDING;

    /// A manager and weights with no tensors at all, which need no device: a
    /// question that gets past its checks fails with `Missing`, and nothing
    /// can have been launched before that.
    fn nothing() -> (Manager, ArcWeights) {
        let arc = ArcWeights {
            model: vec![],
            upper: vec![],
            pointer: vec![],
        };
        (
            Manager::new(Config::new(1 << 20, Policy::EvictLookahead)),
            arc,
        )
    }

    fn ask(ids: &[i32], options: &[usize], kind: QuestionKind) -> ModelError {
        let (mut m, arc) = nothing();
        let out = question(&mut m, &arc, &Question { ids, options, kind });
        assert_eq!(m.expected_accesses(), 0, "a failed call left a plan");
        out.expect_err("the weights are empty")
    }

    fn refusal(ids: &[i32], options: &[usize], kind: QuestionKind) -> String {
        match ask(ids, options, kind) {
            ModelError::Input(why) => why,
            other => panic!("not an input error: {other}"),
        }
    }

    /// The call got as far as looking for its first weight.
    fn accepted(ids: &[i32], options: &[usize], kind: QuestionKind) {
        match ask(ids, options, kind) {
            ModelError::Missing(name) => assert_eq!(name, EMBEDDING),
            other => panic!("not accepted: {other}"),
        }
    }

    /// The offsets 0 to `n - 1`.
    fn first(n: usize) -> Vec<usize> {
        (0..n).collect()
    }

    #[test]
    fn a_noul_question_takes_exactly_two_options() {
        accepted(&[1; 100], &first(2), QuestionKind::Noul);
        for n in [0, 1, 3] {
            let why = refusal(&[1; 100], &first(n), QuestionKind::Noul);
            assert!(
                why.contains("noul") && why.contains(&n.to_string()),
                "{why}"
            );
        }
    }

    #[test]
    fn a_choice_question_takes_1_to_64_options() {
        for n in [1, 64] {
            accepted(&[1; 100], &first(n), QuestionKind::Choice);
        }
        for n in [0, 65] {
            let why = refusal(&[1; 100], &first(n), QuestionKind::Choice);
            assert!(
                why.contains("1 to 64") && why.contains(&n.to_string()),
                "{why}"
            );
        }
    }

    #[test]
    fn a_score_question_takes_1_to_10_options() {
        for n in [1, 10] {
            accepted(&[1; 100], &first(n), QuestionKind::Score);
        }
        for n in [0, 11] {
            let why = refusal(&[1; 100], &first(n), QuestionKind::Score);
            assert!(
                why.contains("1 to 10") && why.contains(&n.to_string()),
                "{why}"
            );
        }
    }

    #[test]
    fn options_that_are_out_of_order_or_repeated_are_refused() {
        for options in [[3, 2], [3, 3]] {
            let why = refusal(&[1; 10], &options, QuestionKind::Noul);
            assert!(why.contains("strictly increasing"), "{why}");
        }
        // Also when only a later pair is wrong.
        refusal(&[1; 10], &[1, 4, 4], QuestionKind::Choice);
    }

    #[test]
    fn an_option_at_or_past_the_last_token_is_refused() {
        // Of 10 tokens the last is token 9, the query's own.
        accepted(&[1; 10], &[3, 8], QuestionKind::Noul);
        for past in [9, 10, usize::MAX] {
            let why = refusal(&[1; 10], &[3, past], QuestionKind::Noul);
            assert!(why.contains("last token"), "{why}");
        }
    }

    #[test]
    fn a_question_over_the_token_limit_is_refused() {
        accepted(&vec![1; MAX_TOKENS], &[1, 2], QuestionKind::Noul);
        let why = refusal(&vec![1; MAX_TOKENS + 1], &[1, 2], QuestionKind::Noul);
        assert!(why.contains("1 to 512 tokens"), "{why}");
    }

    #[test]
    fn no_tokens_and_an_id_outside_the_vocabulary_are_refused() {
        refusal(&[], &[], QuestionKind::Choice);
        let why = refusal(&[1, VOCABULARY as i32, 1], &[0], QuestionKind::Choice);
        assert!(why.contains("vocabulary"), "{why}");
    }

    #[test]
    fn each_kind_has_the_manifests_temperature() {
        assert_eq!(QuestionKind::Noul.temperature(), 1.20193);
        assert_eq!(QuestionKind::Choice.temperature(), 1.03859);
        assert_eq!(QuestionKind::Score.temperature(), 1.8292);
    }

    fn loaded(name: &str, element: Element, shape: &[usize]) -> LoadedTensor {
        LoadedTensor {
            name: name.to_string(),
            element,
            shape: shape.to_vec(),
            id: None,
        }
    }

    fn with_pointer(pointer: Vec<LoadedTensor>) -> ArcWeights {
        ArcWeights {
            model: vec![],
            upper: vec![],
            pointer,
        }
    }

    #[test]
    fn a_pointer_tensor_that_is_absent_or_has_no_id_is_missing() {
        match pointer_ids(&with_pointer(vec![])) {
            Err(ModelError::Missing(name)) => assert_eq!(name, "q.weight"),
            other => panic!("not Missing: {other:?}"),
        }
        let no_ids = vec![
            loaded("q.weight", Element::F32, &[256, HIDDEN]),
            loaded("k.weight", Element::F32, &[256, HIDDEN]),
            loaded("log_scale", Element::F32, &[]),
        ];
        match pointer_ids(&with_pointer(no_ids)) {
            Err(ModelError::Missing(name)) => assert_eq!(name, "q.weight"),
            other => panic!("not Missing: {other:?}"),
        }
    }

    #[test]
    fn a_pointer_tensor_of_the_wrong_shape_or_type_is_refused_and_named() {
        for (bad, wrong) in [
            (0, loaded("q.weight", Element::F32, &[128, HIDDEN])),
            (1, loaded("k.weight", Element::BF16, &[256, HIDDEN])),
            (2, loaded("log_scale", Element::F32, &[1])),
        ] {
            let mut pointer = vec![
                loaded("q.weight", Element::F32, &[256, HIDDEN]),
                loaded("k.weight", Element::F32, &[256, HIDDEN]),
                loaded("log_scale", Element::F32, &[]),
            ];
            let name = wrong.name.clone();
            pointer[bad] = wrong;
            match pointer_ids(&with_pointer(pointer)) {
                Err(ModelError::Input(why)) => assert!(why.contains(&name), "{why}"),
                other => panic!("{name}: not an input error: {other:?}"),
            }
        }
    }

    #[test]
    fn the_logits_are_scaled_dot_products_and_the_probabilities_their_softmax() {
        // Width 4, so sqrt(width) = 2; exp(log_scale) = 1.
        let query = [1.0, 2.0, 0.0, -1.0];
        let keys = [2.0, 0.0, 5.0, 0.0, 0.0, 3.0, 7.0, 0.0];
        let a = answer(&query, &keys, 0.0, 2.0);
        assert_eq!(a.logits, [1.0, 3.0]);
        let (low, high) = (0.5f64.exp(), 1.5f64.exp());
        let want = [low / (low + high), high / (low + high)];
        for (got, want) in a.probabilities.iter().zip(want) {
            assert!((got - want).abs() < 1e-15, "{got} {want}");
        }
        let doubled = answer(&query, &keys, 2.0f32.ln(), 2.0);
        assert!(
            (doubled.logits[1] - 6.0).abs() < 1e-6,
            "{:?}",
            doubled.logits
        );
    }

    #[test]
    fn large_logits_do_not_overflow_the_softmax() {
        let a = answer(&[1.0], &[1000.0, 999.0], 0.0, 1.0);
        let want = 1.0 / (1.0 + (-1.0f64).exp());
        assert!((a.probabilities[0] - want).abs() < 1e-15, "{a:?}");
    }

    #[test]
    fn a_nan_in_one_option_is_not_hidden() {
        let a = answer(&[1.0], &[0.0, f32::NAN], 0.0, 1.0);
        assert_eq!(a.probabilities.len(), 2);
        assert!(a.probabilities.iter().all(|p| p.is_nan()), "{a:?}");
    }
}
