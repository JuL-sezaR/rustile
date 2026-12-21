//! What the model refuses before it launches anything, and what a call that
//! fails leaves behind. Needs a GPU (to make a tensor to hand over) but no
//! weight files: the weights are empty, so a call that got past its checks
//! would fail with `ModelError::Missing`. The one test of a failure later than
//! that uses stand-ins of one element.

use arcmodel::{
    DEPTH, HIDDEN, LAYERS, MAX_TOKENS, ModelError, Question, QuestionKind, layer, mixer, mlp,
    question, signals,
};
use cutile::api;
use cutile::prelude::DeviceOp;
use tiermem::{Config, Hint, Manager, Policy, TierError};
use weights::arc::{ArcWeights, EMBEDDING, NORM};
use weights::{Element, LoadedTensor};

fn empty() -> (Manager, ArcWeights) {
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

#[test]
fn a_layer_and_a_mixer_refuse_a_sequence_over_the_limit_before_using_a_weight() {
    let (mut m, arc) = empty();
    let x = api::zeros::<f32>(&[MAX_TOKENS + 1, HIDDEN])
        .sync()
        .expect("allocate");
    let layer = layer(&mut m, &arc, 0, &x);
    assert!(matches!(layer, Err(ModelError::Input(_))), "{layer:?}");
    let mixer = mixer(&mut m, &arc, 3, &x);
    assert!(matches!(mixer, Err(ModelError::Input(_))), "{mixer:?}");
}

#[test]
fn the_mlp_half_has_no_sequence_limit_of_its_own() {
    let (mut m, arc) = empty();
    let x = api::zeros::<f32>(&[MAX_TOKENS + 1, HIDDEN])
        .sync()
        .expect("allocate");
    // It gets as far as looking for a weight.
    let out = mlp(&mut m, &arc, 0, &x);
    assert!(matches!(out, Err(ModelError::Missing(_))), "{out:?}");
}

#[test]
fn the_upper_layers_get_as_far_as_looking_for_their_weights() {
    let (mut m, arc) = empty();
    let x = api::zeros::<f32>(&[1, HIDDEN]).sync().expect("allocate");
    let missing = |out: Result<_, ModelError>| match out {
        Err(ModelError::Missing(name)) => name,
        other => panic!("not Missing: {other:?}"),
    };
    // The first and the last; 23 is a full attention layer.
    for i in [LAYERS, DEPTH - 1] {
        let first = format!("layers.{i}.input_layernorm.weight");
        assert_eq!(missing(layer(&mut m, &arc, i, &x)), first);
        assert_eq!(missing(mixer(&mut m, &arc, i, &x)), first);
        let norm = format!("layers.{i}.post_attention_layernorm.weight");
        assert_eq!(missing(mlp(&mut m, &arc, i, &x)), norm);
    }
}

#[test]
fn a_layer_past_arc_is_refused_by_every_entry_point_before_using_a_weight() {
    let (mut m, arc) = empty();
    let x = api::zeros::<f32>(&[1, HIDDEN]).sync().expect("allocate");
    for past in [DEPTH, DEPTH + 12, usize::MAX] {
        let layer = layer(&mut m, &arc, past, &x);
        assert!(
            matches!(layer, Err(ModelError::Input(_))),
            "{past}: {layer:?}"
        );
        let mixer = mixer(&mut m, &arc, past, &x);
        assert!(
            matches!(mixer, Err(ModelError::Input(_))),
            "{past}: {mixer:?}"
        );
        let mlp = mlp(&mut m, &arc, past, &x);
        assert!(matches!(mlp, Err(ModelError::Input(_))), "{past}: {mlp:?}");
    }
}

#[test]
fn the_signal_heads_refuse_a_row_or_a_width_that_does_not_fit_before_using_a_weight() {
    let (mut m, arc) = empty();
    let x = api::zeros::<f32>(&[3, HIDDEN]).sync().expect("allocate");
    for row in [3, 4, usize::MAX] {
        let out = signals(&mut m, &arc, &x, row);
        assert!(matches!(out, Err(ModelError::Input(_))), "{row}: {out:?}");
    }
    let narrow = api::zeros::<f32>(&[3, HIDDEN - 1])
        .sync()
        .expect("allocate");
    let out = signals(&mut m, &arc, &narrow, 0);
    assert!(matches!(out, Err(ModelError::Input(_))), "{out:?}");
}

#[test]
fn the_signal_heads_look_for_their_weights_once_the_row_is_accepted() {
    let (mut m, arc) = empty();
    let x = api::zeros::<f32>(&[3, HIDDEN]).sync().expect("allocate");
    match signals(&mut m, &arc, &x, 2) {
        Err(ModelError::Missing(name)) => assert_eq!(name, "signals.pii.payload.mean"),
        other => panic!("not Missing: {other:?}"),
    }
}

/// Weights that pass every check of a question, under `budget` bytes. Each
/// tensor holds one element, whatever shape it is listed with.
fn stand_ins(budget: usize) -> (Manager, ArcWeights) {
    let mut m = Manager::new(Config::new(budget, Policy::EvictLookahead));
    let mut tensor = |name: &str, shape: &[usize]| LoadedTensor {
        name: name.to_string(),
        element: Element::F32,
        shape: shape.to_vec(),
        id: Some(
            m.register_host(&[0.0f32], &[1], Hint::Evictable)
                .expect("register"),
        ),
    };
    let arc = ArcWeights {
        model: vec![tensor(EMBEDDING, &[1]), tensor(NORM, &[HIDDEN])],
        upper: vec![],
        pointer: vec![
            tensor("q.weight", &[256, HIDDEN]),
            tensor("k.weight", &[256, HIDDEN]),
            tensor("log_scale", &[]),
        ],
    };
    (m, arc)
}

#[test]
fn a_question_refused_by_its_checks_leaves_the_callers_plan_alone() {
    let (mut m, mut arc) = stand_ins(1);
    m.expect_accesses(&[arc.pointer[0].id.unwrap()]).unwrap();
    let ask = |m: &mut Manager, arc: &ArcWeights, options: &[usize]| {
        let q = Question {
            ids: &[1, 2, 3],
            options,
            kind: QuestionKind::Noul,
        };
        question(m, arc, &q)
    };
    let out = ask(&mut m, &arc, &[1, 0]);
    assert!(matches!(out, Err(ModelError::Input(_))), "{out:?}");
    assert_eq!(m.expected_accesses(), 1);
    // The norm is one of the tensors looked up before the pass declares.
    arc.model.pop();
    let out = ask(&mut m, &arc, &[0, 1]);
    assert!(matches!(out, Err(ModelError::Missing(_))), "{out:?}");
    assert_eq!(m.expected_accesses(), 1);
}

#[test]
fn a_question_that_fails_after_declaring_its_plan_leaves_none_behind() {
    // One byte: making the first stage's weights resident fails. The rotary
    // tables are on the device by then; no kernel has run.
    let (mut m, arc) = stand_ins(1);
    let q = Question {
        ids: &[1, 2, 3],
        options: &[0, 1],
        kind: QuestionKind::Noul,
    };
    // A plan the caller declared is gone after such a pass too. This does not
    // show whether it was dropped before the pass or after it.
    m.expect_accesses(&[arc.pointer[0].id.unwrap()]).unwrap();
    for _ in 0..2 {
        let out = question(&mut m, &arc, &q);
        assert!(
            matches!(out, Err(ModelError::Tier(TierError::BudgetExceeded { .. }))),
            "{out:?}"
        );
        assert_eq!(m.expected_accesses(), 0, "a failed pass left its plan");
    }
}
