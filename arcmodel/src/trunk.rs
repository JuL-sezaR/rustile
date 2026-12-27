//! The trunk: embedding, decoder layers 0 to 11 and the final norm.

use std::sync::Arc;

use cutile::api;
use cutile::half::bf16;
use cutile::prelude::*;
use tiermem::{Manager, TensorId};
use tilekernels::{gather, one_wait, rmsnorm_zero_centered};
use weights::arc::{ArcWeights, EMBEDDING};

use crate::mixer::Taps;
use crate::rope::Rope;
use crate::{EPS, HIDDEN, LAYERS, MAX_TOKENS, ModelError, check_mixer_input, mixer, mlp, weight};

/// Rows of the embedding table.
pub const VOCABULARY: usize = 248_320;

/// Checks token ids before anything is launched. The gather kernel would
/// give a row of zeros for an id outside the table, not an error.
pub(crate) fn check_ids(ids: &[i32]) -> Result<(), ModelError> {
    if ids.is_empty() || ids.len() > MAX_TOKENS {
        return Err(ModelError::Input(format!(
            "a sequence has 1 to {MAX_TOKENS} tokens, not {}",
            ids.len()
        )));
    }
    match ids
        .iter()
        .find(|&&id| usize::try_from(id).map_or(true, |id| id >= VOCABULARY))
    {
        Some(id) => Err(ModelError::Input(format!(
            "token id {id} is outside the vocabulary of {VOCABULARY}"
        ))),
        None => Ok(()),
    }
}

/// The embedding table's id, or [`ModelError::Missing`] if the weights have
/// none.
pub(crate) fn embedding(arc: &ArcWeights) -> Result<TensorId, ModelError> {
    arc.embedding()
        .ok_or_else(|| ModelError::Missing(EMBEDDING.to_string()))
}

/// Decoder layer `i` (0 to 23) on `x`, `[tokens, 1024]`: both halves, with the
/// layer's weights made resident once and its kernels waited for once.
pub fn layer(
    mgr: &mut Manager,
    arc: &ArcWeights,
    i: usize,
    x: &Tensor<f32>,
) -> Result<Tensor<f32>, ModelError> {
    layer_with(mgr, arc, i, x, None)
}

/// [`layer`] with the rotary tables of a pass that already has them.
pub(crate) fn layer_with(
    mgr: &mut Manager,
    arc: &ArcWeights,
    i: usize,
    x: &Tensor<f32>,
    rope: Option<&Rope>,
) -> Result<Tensor<f32>, ModelError> {
    check_mixer_input(i, x)?;
    let built = match rope {
        Some(_) => None,
        None => mixer::rope_for(i, x)?,
    };
    let rope = rope.or(built.as_ref());
    mgr.ensure_resident(&arc.layer(i))?;
    // Shared from here to the wait: nothing can be evicted under a kernel.
    let mgr = &*mgr;
    one_wait(|queue| {
        let mid = mixer::resident(queue, mgr, arc, i, x, rope, &mut Taps::none())?;
        mlp::resident(queue, mgr, arc, i, &mid)
    })
}

/// Where a pass takes the embedding rows of its token ids from. Both give the
/// same output, bit for bit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Embedding {
    /// The table is made resident on the device and gathered there. It needs
    /// a budget of the table's size (485 MiB).
    Device,
    /// The rows are read from the table's copy in host memory
    /// ([`Manager::host_rows`]) and uploaded; the table is never declared or
    /// made resident. It needs a host copy: weights loaded by
    /// [`weights::arc`] have one until something writes to the table.
    HostRows,
}

/// The embedding rows of `ids` as F32, `[tokens, 1024]`.
pub fn embed(mgr: &mut Manager, arc: &ArcWeights, ids: &[i32]) -> Result<Tensor<f32>, ModelError> {
    embed_with(mgr, arc, ids, Embedding::Device)
}

/// [`embed`] with the rows taken from `from`.
///
/// With [`Embedding::HostRows`] a table without a host copy is
/// [`ModelError::Input`]: there is no fallback to the device, because that
/// would need the budget the caller chose this option to avoid.
pub fn embed_with(
    mgr: &mut Manager,
    arc: &ArcWeights,
    ids: &[i32],
    from: Embedding,
) -> Result<Tensor<f32>, ModelError> {
    check_ids(ids)?;
    let table = embedding(arc)?;
    if from == Embedding::HostRows {
        // `check_ids` has shown every id to be in 0..VOCABULARY.
        let rows: Vec<usize> = ids.iter().map(|&id| id as usize).collect();
        let Some(values) = mgr.host_rows::<bf16>(table, &rows)? else {
            return Err(ModelError::Input(
                "the embedding table has no copy in host memory (it is only on the device, \
                 was written to, or is rebuilt rather than spilled); use Embedding::Device"
                    .to_string(),
            ));
        };
        // BF16 to F32 is exact, so these are the bits the device path gives.
        let values: Vec<f32> = values.into_iter().map(f32::from).collect();
        return Ok(api::copy_host_vec_to_device(&Arc::new(values))
            .sync()?
            .reshape(&[ids.len(), HIDDEN])?);
    }
    mgr.ensure_resident(&[table])?;
    let ids_on_device = api::copy_host_vec_to_device(&Arc::new(ids.to_vec()))
        .sync()?
        .reshape(&[ids.len()])?;
    let rows = gather(mgr.tensor::<bf16>(table)?, &ids_on_device)?;
    // cutile's `convert` takes one dimension.
    let flat = rows.reshape(&[ids.len() * HIDDEN])?;
    Ok(api::convert::<bf16, f32>(Arc::new(flat))
        .sync()?
        .reshape(&[ids.len(), HIDDEN])?)
}

/// The trunk's output for one sequence of token ids: the embedding, layers 0
/// to 11 and the final norm, `[tokens, 1024]`.
///
/// Tells the manager the order it will ask for the weights in
/// ([`Manager::expect_accesses`]), then makes each stage's weights resident
/// as it gets to it, so the budget only has to hold the largest stage (the
/// embedding table).
///
/// The access plan is the pass's own: one declared before the call is
/// discarded, and none is left behind, also when the pass fails.
pub fn trunk(mgr: &mut Manager, arc: &ArcWeights, ids: &[i32]) -> Result<Tensor<f32>, ModelError> {
    trunk_with(mgr, arc, ids, Embedding::Device)
}

/// [`trunk`] with the embedding rows taken from `from`. With
/// [`Embedding::HostRows`] the table is left out of the access plan, and the
/// budget only has to hold the largest layer.
pub fn trunk_with(
    mgr: &mut Manager,
    arc: &ArcWeights,
    ids: &[i32],
    from: Embedding,
) -> Result<Tensor<f32>, ModelError> {
    check_ids(ids)?;
    let table = embedding(arc)?;
    let norm = weight(arc, "norm.weight")?;
    let mut order: Vec<TensorId> = Vec::new();
    if from == Embedding::Device {
        order.push(table);
    }
    order.extend((0..LAYERS).flat_map(|i| arc.layer(i)));
    order.push(norm);
    // Declarations are appended to what is there, and a failed pass would
    // leave the rest of its own to steer later eviction.
    mgr.clear_expected();
    mgr.expect_accesses(&order)?;
    let out = forward(mgr, arc, ids, norm, from);
    mgr.clear_expected();
    out
}

/// The stages of [`trunk`], in the order it declares them.
fn forward(
    mgr: &mut Manager,
    arc: &ArcWeights,
    ids: &[i32],
    norm: TensorId,
    from: Embedding,
) -> Result<Tensor<f32>, ModelError> {
    // One set of tables for every full attention layer of the pass.
    let rope = Rope::new(ids.len())?;
    let x = lower(mgr, arc, ids, &rope, from)?;
    final_norm(mgr, norm, &x)
}

/// The embedding and decoder layers 0 to 11: layer 11's output before the
/// norm, which the trunk normalizes and the question head's layers take as it
/// is. `rope` is the pass's rotary tables, for `ids.len()` tokens.
pub(crate) fn lower(
    mgr: &mut Manager,
    arc: &ArcWeights,
    ids: &[i32],
    rope: &Rope,
    from: Embedding,
) -> Result<Tensor<f32>, ModelError> {
    let mut x = embed_with(mgr, arc, ids, from)?;
    for i in 0..LAYERS {
        x = layer_with(mgr, arc, i, &x, Some(rope))?;
    }
    Ok(x)
}

/// The model's final norm, whose weight is `norm`, on `x`, once the weight is
/// resident.
pub(crate) fn final_norm(
    mgr: &mut Manager,
    norm: TensorId,
    x: &Tensor<f32>,
) -> Result<Tensor<f32>, ModelError> {
    mgr.ensure_resident(&[norm])?;
    Ok(rmsnorm_zero_centered(x, mgr.tensor::<bf16>(norm)?, EPS)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tiermem::{Config, Policy};

    fn refused(ids: &[i32]) -> bool {
        matches!(check_ids(ids), Err(ModelError::Input(_)))
    }

    #[test]
    fn ids_inside_the_vocabulary_are_accepted_up_to_the_limit() {
        assert!(check_ids(&[0, VOCABULARY as i32 - 1]).is_ok());
        assert!(check_ids(&vec![1; MAX_TOKENS]).is_ok());
    }

    #[test]
    fn ids_outside_the_vocabulary_or_too_many_or_none_are_refused() {
        assert!(refused(&[]));
        assert!(refused(&[-1]));
        assert!(refused(&[5, VOCABULARY as i32]));
        assert!(refused(&vec![1; MAX_TOKENS + 1]));
    }

    /// A manager and weights with no tensors at all, which need no device.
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

    fn missing<T>(result: Result<T, ModelError>) -> String {
        match result {
            Err(ModelError::Missing(name)) => name,
            Err(other) => panic!("not a Missing error: {other}"),
            Ok(_) => panic!("expected an error"),
        }
    }

    #[test]
    fn embed_reports_a_missing_embedding_table_instead_of_panicking() {
        let (mut m, arc) = nothing();
        assert_eq!(missing(embed(&mut m, &arc, &[1, 2, 3])), EMBEDDING);
    }

    #[test]
    fn trunk_names_the_embedding_table_first_when_it_and_the_norm_are_missing() {
        let (mut m, arc) = nothing();
        assert_eq!(missing(trunk(&mut m, &arc, &[1, 2, 3])), EMBEDDING);
        assert_eq!(m.expected_accesses(), 0, "no plan was left behind");
    }
}
