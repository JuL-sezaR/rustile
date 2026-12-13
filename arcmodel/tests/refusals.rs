//! What the model refuses before it launches anything. Needs a GPU (to make
//! a tensor to hand over) but no weight files: the weights are empty, so a
//! call that got past its checks would fail with `ModelError::Missing`.

use arcmodel::{HIDDEN, ModelError, layer, mixer, mlp};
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
