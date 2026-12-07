//! The MLP half of a decoder layer: `x + down(silu(gate(h)) * up(h))`, with
//! `h = norm(x)`.

use cutile::half::bf16;
use cutile::prelude::Tensor;
use tiermem::Manager;
use tilekernels::{add, linear_bf16w, rmsnorm_zero_centered, silu_mul};
use weights::arc::ArcWeights;

use crate::{EPS, ModelError, check_layer_input, layer_weight};

/// The second half of decoder layer `layer`: `x + mlp(norm(x))`, where `x`,
/// `[tokens, 1024]`, is the layer's input plus its mixer's output. Makes the
/// layer's weights resident.
pub fn mlp(
    mgr: &mut Manager,
    arc: &ArcWeights,
    layer: usize,
    x: &Tensor<f32>,
) -> Result<Tensor<f32>, ModelError> {
    check_layer_input(layer, x)?;
    mgr.ensure_resident(&arc.layer(layer))?;
    resident(mgr, arc, layer, x)
}

/// [`mlp`] for a layer already resident.
pub(crate) fn resident(
    mgr: &Manager,
    arc: &ArcWeights,
    layer: usize,
    x: &Tensor<f32>,
) -> Result<Tensor<f32>, ModelError> {
    let w = |name: &str| -> Result<&Tensor<bf16>, ModelError> {
        Ok(mgr.tensor(layer_weight(arc, layer, name)?)?)
    };
    let h = rmsnorm_zero_centered(x, w("post_attention_layernorm.weight")?, EPS)?;
    let gate = linear_bf16w(&h, w("mlp.gate_proj.weight")?, None)?;
    let up = linear_bf16w(&h, w("mlp.up_proj.weight")?, None)?;
    let h = silu_mul(&gate, &up)?;
    let h = linear_bf16w(&h, w("mlp.down_proj.weight")?, None)?;
    Ok(add(x, &h)?)
}
