//! The first half of a decoder layer: `x + mixer(norm(x))`, where the mixer
//! is full attention in every fourth layer and linear attention in the rest.

use cutile::half::bf16;
use cutile::prelude::Tensor;
use tiermem::Manager;
use tilekernels::{Queue, one_wait};
use weights::arc::ArcWeights;

use crate::rope::Rope;
use crate::{EPS, ModelError, attention, check_mixer_input, layer_weight, linear_attention};

/// Receives each intermediate of a forward pass by name, so a test can
/// compare it with the reference's.
pub type Tap<'a> = &'a mut dyn FnMut(&str, &Tensor<f32>);

/// The tap of a pass, if it has one.
pub(crate) struct Taps<'a>(Option<Tap<'a>>);

impl Taps<'_> {
    pub(crate) fn none() -> Self {
        Taps(None)
    }

    /// Hands `t` to the tap, having waited for the queue so that the host may
    /// read it. Without a tap nothing happens and nothing is waited for.
    pub(crate) fn show(
        &mut self,
        queue: &mut Queue<'_>,
        name: &str,
        t: &Tensor<f32>,
    ) -> Result<(), ModelError> {
        if let Some(tap) = &mut self.0 {
            queue.wait()?;
            tap(name, t);
        }
        Ok(())
    }
}

/// Whether decoder layer `layer` uses full attention, as every fourth one does
/// (3, 7, 11, 15, 19 and 23); the others use linear attention.
pub fn is_full_attention(layer: usize) -> bool {
    layer % 4 == 3
}

/// `x + mixer(norm(x))` for decoder layer `layer`, with `x`
/// `[tokens, 1024]` the layer's input. Makes the layer's weights resident and
/// waits for its kernels once.
pub fn mixer(
    mgr: &mut Manager,
    arc: &ArcWeights,
    layer: usize,
    x: &Tensor<f32>,
) -> Result<Tensor<f32>, ModelError> {
    half(mgr, arc, layer, x, Taps::none())
}

/// [`mixer`], handing `tap` the normed input as `"normed"`, the mixer's
/// output as `"mixer"` and the mixer's own intermediates. It waits before each
/// call of `tap`, so that `tap` can read the tensor on the host.
pub fn mixer_tapped(
    mgr: &mut Manager,
    arc: &ArcWeights,
    layer: usize,
    x: &Tensor<f32>,
    tap: Tap<'_>,
) -> Result<Tensor<f32>, ModelError> {
    half(mgr, arc, layer, x, Taps(Some(tap)))
}

/// The mixer half on a queue of its own.
fn half(
    mgr: &mut Manager,
    arc: &ArcWeights,
    layer: usize,
    x: &Tensor<f32>,
    mut taps: Taps<'_>,
) -> Result<Tensor<f32>, ModelError> {
    check_mixer_input(layer, x)?;
    let rope = rope_for(layer, x)?;
    mgr.ensure_resident(&arc.layer(layer))?;
    let mgr = &*mgr;
    one_wait(|queue| resident(queue, mgr, arc, layer, x, rope.as_ref(), &mut taps))
}

/// The rotary tables for `x`'s tokens if layer `layer` needs them. Building
/// them waits, so it is done before the layer's queue.
pub(crate) fn rope_for(layer: usize, x: &Tensor<f32>) -> Result<Option<Rope>, ModelError> {
    if !is_full_attention(layer) {
        return Ok(None);
    }
    Ok(Some(Rope::new(x.shape()[0] as usize)?))
}

/// The mixer half of a layer already resident, on `queue`. A full attention
/// layer needs `rope`, the rotary tables for `x`'s tokens ([`rope_for`] builds
/// them); a linear attention layer does not read it.
pub(crate) fn resident<'env>(
    queue: &mut Queue<'env>,
    mgr: &'env Manager,
    arc: &ArcWeights,
    layer: usize,
    x: &Tensor<f32>,
    rope: Option<&Rope>,
    taps: &mut Taps<'_>,
) -> Result<Tensor<f32>, ModelError> {
    let norm = mgr.tensor::<bf16>(layer_weight(arc, layer, "input_layernorm.weight")?)?;
    let h = queue.rmsnorm_zero_centered(x, norm, EPS)?;
    taps.show(queue, "normed", &h)?;
    let out = if is_full_attention(layer) {
        let rope = rope.expect("every caller passes a full attention layer its tables");
        attention::resident(queue, mgr, arc, layer, &h, rope, taps)?
    } else {
        linear_attention::resident(queue, mgr, arc, layer, &h, taps)?
    };
    taps.show(queue, "mixer", &out)?;
    Ok(queue.add(x, &out)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_fourth_layer_uses_full_attention() {
        // `layer_types` of ARC's config, repeated for the upper twelve.
        let full: Vec<usize> = (0..crate::DEPTH)
            .filter(|&i| is_full_attention(i))
            .collect();
        assert_eq!(full, [3, 7, 11, 15, 19, 23]);
    }
}
