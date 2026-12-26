//! The MLP half of a decoder layer: `x + down(silu(gate(h)) * up(h))`, with
//! `h = norm(x)`.

use cutile::half::bf16;
use cutile::prelude::Tensor;
use tiermem::Manager;
use tilekernels::{Queue, one_wait};
use weights::arc::ArcWeights;

use crate::{EPS, ModelError, check_mlp_input, layer_weight};

/// The second half of decoder layer `layer`: `x + mlp(norm(x))`, where `x`,
/// `[tokens, 1024]`, is the layer's input plus its mixer's output. Makes the
/// layer's weights resident and waits for its kernels once.
pub fn mlp(
    mgr: &mut Manager,
    arc: &ArcWeights,
    layer: usize,
    x: &Tensor<f32>,
) -> Result<Tensor<f32>, ModelError> {
    check_mlp_input(layer, x)?;
    mgr.ensure_resident(&arc.layer(layer))?;
    let mgr = &*mgr;
    one_wait(|queue| resident(queue, mgr, arc, layer, x))
}

/// [`mlp`] for a layer already resident, on `queue`.
pub(crate) fn resident<'env>(
    queue: &mut Queue<'env>,
    mgr: &'env Manager,
    arc: &ArcWeights,
    layer: usize,
    x: &Tensor<f32>,
) -> Result<Tensor<f32>, ModelError> {
    let w = |name: &str| -> Result<&'env Tensor<bf16>, ModelError> {
        Ok(mgr.tensor(layer_weight(arc, layer, name)?)?)
    };
    let h = queue.rmsnorm_zero_centered(x, w("post_attention_layernorm.weight")?, EPS)?;
    let gate = queue.linear_bf16w_split(&h, w("mlp.gate_proj.weight")?, None)?;
    let up = queue.linear_bf16w_split(&h, w("mlp.up_proj.weight")?, None)?;
    let h = queue.silu_mul(&gate, &up)?;
    let h = queue.linear_bf16w_split(&h, w("mlp.down_proj.weight")?, None)?;
    Ok(queue.add(x, &h)?)
}
