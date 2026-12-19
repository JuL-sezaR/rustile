//! Full attention (every fourth layer): 8 query heads over 2 key/value heads
//! of 256, norms on q and k, rotary positions and an output gate.

use cutile::half::bf16;
use cutile::prelude::*;
use tiermem::Manager;
use tilekernels::{
    grouped_causal_attention, linear_bf16w, rmsnorm_zero_centered, sigmoid_mul, take_blocks,
};
use weights::arc::ArcWeights;

use crate::rope::{HEAD, Rope};
use crate::{EPS, ModelError, Tap, layer_weight};

const HEADS: usize = 8;

/// Norms each head of `x`, `[tokens, heads * 256]`, on its own.
fn norm_heads(x: Tensor<f32>, w: &Tensor<bf16>) -> Result<Tensor<f32>, ModelError> {
    let (tokens, width) = (x.shape()[0] as usize, x.shape()[1] as usize);
    // A reshape only changes the shape; nothing is copied.
    let rows = x.reshape(&[tokens * (width / HEAD), HEAD])?;
    Ok(rmsnorm_zero_centered(&rows, w, EPS)?.reshape(&[tokens, width])?)
}

/// The attention of a resident layer on its normed input `h`,
/// `[tokens, 1024]`. `rope` holds the rotary tables for `tokens`; with `None`
/// they are built here.
pub(crate) fn resident(
    mgr: &Manager,
    arc: &ArcWeights,
    layer: usize,
    h: &Tensor<f32>,
    rope: Option<&Rope>,
    tap: Tap<'_>,
) -> Result<Tensor<f32>, ModelError> {
    let w = |name: &str| -> Result<&Tensor<bf16>, ModelError> {
        Ok(mgr.tensor(layer_weight(arc, layer, name)?)?)
    };
    let tokens = h.shape()[0] as usize;

    // q_proj holds, head by head, 256 columns of q and 256 of the gate.
    let q_and_gate = linear_bf16w(h, w("self_attn.q_proj.weight")?, None)?;
    let q = take_blocks(&q_and_gate, HEAD, 0, 2, HEADS)?;
    let gate = take_blocks(&q_and_gate, HEAD, 1, 2, HEADS)?;

    let q = norm_heads(q, w("self_attn.q_norm.weight")?)?;
    tap("q_normed", &q);
    let k = linear_bf16w(h, w("self_attn.k_proj.weight")?, None)?;
    let k = norm_heads(k, w("self_attn.k_norm.weight")?)?;
    tap("k_normed", &k);
    let v = linear_bf16w(h, w("self_attn.v_proj.weight")?, None)?;
    tap("v", &v);

    let built;
    let rope = match rope {
        Some(rope) => rope,
        None => {
            built = Rope::new(tokens)?;
            &built
        }
    };
    let q = rope.apply(&q)?;
    tap("q_rope", &q);
    let k = rope.apply(&k)?;
    tap("k_rope", &k);

    let attention = grouped_causal_attention(&q, &k, &v, HEAD)?;
    tap("attention", &attention);
    let gated = sigmoid_mul(&attention, &gate)?;
    tap("gated", &gated);
    Ok(linear_bf16w(&gated, w("self_attn.o_proj.weight")?, None)?)
}
