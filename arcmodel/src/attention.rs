//! Full attention (every fourth layer): 8 query heads over 2 key/value heads
//! of 256, norms on q and k, rotary positions and an output gate.

use cutile::half::bf16;
use cutile::prelude::*;
use tiermem::Manager;
use tilekernels::Queue;
use weights::arc::ArcWeights;

use crate::mixer::Taps;
use crate::rope::{HEAD, Rope};
use crate::{EPS, ModelError, layer_weight};

const HEADS: usize = 8;

/// Norms each head of `x`, `[tokens, heads * 256]`, on its own.
fn norm_heads<'env>(
    queue: &mut Queue<'env>,
    x: Tensor<f32>,
    w: &'env Tensor<bf16>,
) -> Result<Tensor<f32>, ModelError> {
    let (tokens, width) = (x.shape()[0] as usize, x.shape()[1] as usize);
    // A reshape only changes the shape; nothing is copied.
    let rows = x.reshape(&[tokens * (width / HEAD), HEAD])?;
    Ok(queue
        .rmsnorm_zero_centered(&rows, w, EPS)?
        .reshape(&[tokens, width])?)
}

/// The attention of a resident layer on its normed input `h`,
/// `[tokens, 1024]`. `rope` holds the rotary tables for `tokens`; with `None`
/// they are built here.
pub(crate) fn resident<'env>(
    queue: &mut Queue<'env>,
    mgr: &'env Manager,
    arc: &ArcWeights,
    layer: usize,
    h: &Tensor<f32>,
    rope: Option<&Rope>,
    taps: &mut Taps<'_>,
) -> Result<Tensor<f32>, ModelError> {
    let w = |name: &str| -> Result<&'env Tensor<bf16>, ModelError> {
        Ok(mgr.tensor(layer_weight(arc, layer, name)?)?)
    };
    let tokens = h.shape()[0] as usize;

    // q_proj holds, head by head, 256 columns of q and 256 of the gate.
    let q_and_gate = queue.linear_bf16w_split(h, w("self_attn.q_proj.weight")?, None)?;
    let q = queue.take_blocks(&q_and_gate, HEAD, 0, 2, HEADS)?;
    let gate = queue.take_blocks(&q_and_gate, HEAD, 1, 2, HEADS)?;

    let q = norm_heads(queue, q, w("self_attn.q_norm.weight")?)?;
    taps.show(queue, "q_normed", &q)?;
    let k = queue.linear_bf16w_split(h, w("self_attn.k_proj.weight")?, None)?;
    let k = norm_heads(queue, k, w("self_attn.k_norm.weight")?)?;
    taps.show(queue, "k_normed", &k)?;
    let v = queue.linear_bf16w_split(h, w("self_attn.v_proj.weight")?, None)?;
    taps.show(queue, "v", &v)?;

    let built;
    let rope = match rope {
        Some(rope) => rope,
        None => {
            built = Rope::new(tokens)?;
            &built
        }
    };
    let q = rope.apply(queue, &q)?;
    taps.show(queue, "q_rope", &q)?;
    let k = rope.apply(queue, &k)?;
    taps.show(queue, "k_rope", &k)?;

    let attention = queue.grouped_causal_attention(&q, &k, &v, HEAD)?;
    taps.show(queue, "attention", &attention)?;
    let gated = queue.sigmoid_mul(&attention, &gate)?;
    taps.show(queue, "gated", &gated)?;
    Ok(queue.linear_bf16w_split(&gated, w("self_attn.o_proj.weight")?, None)?)
}
