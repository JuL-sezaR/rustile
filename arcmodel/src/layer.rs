//! The first half of a decoder layer: `x + mixer(norm(x))`, where the mixer
//! is full attention in every fourth layer and linear attention in the rest.

use cutile::half::bf16;
use cutile::prelude::Tensor;
use tiermem::Manager;
use tilekernels::{add, rmsnorm_zero_centered};
use weights::arc::ArcWeights;

use crate::{EPS, ModelError, attention, check_layer_input, layer_weight};

/// Receives each intermediate of a forward pass by name, so a test can
/// compare it with the reference's.
pub type Tap<'a> = &'a mut dyn FnMut(&str, &Tensor<f32>);

/// Whether decoder layer `layer` uses full attention (layers 3, 7 and 11 of
/// the trunk); the others use linear attention.
pub fn is_full_attention(layer: usize) -> bool {
    layer % 4 == 3
}

/// `x + mixer(norm(x))` for decoder layer `layer`, with `x`
/// `[tokens, 1024]` the layer's input. Makes the layer's weights resident.
pub fn mixer(
    mgr: &mut Manager,
    arc: &ArcWeights,
    layer: usize,
    x: &Tensor<f32>,
) -> Result<Tensor<f32>, ModelError> {
    mixer_tapped(mgr, arc, layer, x, &mut |_, _| {})
}

/// [`mixer`], handing `tap` the normed input as `"normed"`, the mixer's
/// output as `"mixer"` and the mixer's own intermediates.
pub fn mixer_tapped(
    mgr: &mut Manager,
    arc: &ArcWeights,
    layer: usize,
    x: &Tensor<f32>,
    tap: Tap<'_>,
) -> Result<Tensor<f32>, ModelError> {
    check_layer_input(layer, x)?;
    mgr.ensure_resident(&arc.layer(layer))?;
    resident(mgr, arc, layer, x, tap)
}

/// [`mixer_tapped`] for a layer already resident.
pub(crate) fn resident(
    mgr: &Manager,
    arc: &ArcWeights,
    layer: usize,
    x: &Tensor<f32>,
    tap: Tap<'_>,
) -> Result<Tensor<f32>, ModelError> {
    let norm = mgr.tensor::<bf16>(layer_weight(arc, layer, "input_layernorm.weight")?)?;
    let h = rmsnorm_zero_centered(x, norm, EPS)?;
    tap("normed", &h);
    if !is_full_attention(layer) {
        return Err(ModelError::Input(format!(
            "layer {layer} uses linear attention, which is not implemented yet"
        )));
    }
    let out = attention::resident(mgr, arc, layer, &h, tap)?;
    tap("mixer", &out);
    Ok(add(x, &out)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_fourth_layer_uses_full_attention() {
        // `layer_types` of ARC's config.
        let full: Vec<usize> = (0..crate::LAYERS)
            .filter(|&i| is_full_attention(i))
            .collect();
        assert_eq!(full, [3, 7, 11]);
    }
}
