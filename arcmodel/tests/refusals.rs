//! What the model refuses before it launches anything. Needs a GPU (to make
//! a tensor to hand over) but no weight files: the weights are empty, so a
//! call that got past its checks would fail with `ModelError::Missing`.

use arcmodel::{HIDDEN, LAYERS, ModelError, layer, mixer, mlp, signals};
use cutile::api;
use cutile::prelude::DeviceOp;
use tiermem::{Config, Manager, Policy};
use tilekernels::tiles::MAX_SEQUENCE;
use weights::arc::ArcWeights;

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
    let x = api::zeros::<f32>(&[MAX_SEQUENCE + 1, HIDDEN])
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
    let x = api::zeros::<f32>(&[MAX_SEQUENCE + 1, HIDDEN])
        .sync()
        .expect("allocate");
    // It gets as far as looking for a weight.
    let out = mlp(&mut m, &arc, 0, &x);
    assert!(matches!(out, Err(ModelError::Missing(_))), "{out:?}");
}

#[test]
fn a_layer_past_the_trunk_is_refused_by_every_entry_point_before_using_a_weight() {
    // Layer 12 is the question head's, which the trunk does not run.
    let (mut m, arc) = empty();
    let x = api::zeros::<f32>(&[1, HIDDEN]).sync().expect("allocate");
    for past in [LAYERS, LAYERS + 12, usize::MAX] {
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
