//! Linear attention (all but every fourth layer): a gated delta rule with 16
//! heads of 128, after a causal convolution of width 4.

use cutile::half::bf16;
use cutile::prelude::*;
use tiermem::Manager;
use tilekernels::Queue;
use weights::arc::ArcWeights;

use crate::mixer::Taps;
use crate::{EPS, ModelError, layer_weight};

const HEADS: usize = 16;
const HEAD: usize = 128;

/// The linear attention of a resident layer on its normed input `h`,
/// `[tokens, 1024]`.
pub(crate) fn resident<'env>(
    queue: &mut Queue<'env>,
    mgr: &'env Manager,
    arc: &ArcWeights,
    layer: usize,
    h: &Tensor<f32>,
    taps: &mut Taps<'_>,
) -> Result<Tensor<f32>, ModelError> {
    let id = |name: &str| layer_weight(arc, layer, &format!("linear_attn.{name}"));
    let w = |name: &str| -> Result<&'env Tensor<bf16>, ModelError> { Ok(mgr.tensor(id(name)?)?) };
    // `A_log` and the gated norm's weight are the layer's two F32 tensors.
    let f = |name: &str| -> Result<&'env Tensor<f32>, ModelError> { Ok(mgr.tensor(id(name)?)?) };
    let tokens = h.shape()[0] as usize;

    let qkv = queue.linear_bf16w_split(h, w("in_proj_qkv.weight")?, None)?;
    taps.show(queue, "qkv_proj", &qkv)?;
    let qkv = queue.causal_conv_silu(&qkv, w("conv1d.weight")?)?;
    // 16 heads of q, then 16 of k, then 16 of v.
    let q = queue.take_blocks(&qkv, HEAD, 0, 1, HEADS)?;
    taps.show(queue, "query", &q)?;
    let k = queue.take_blocks(&qkv, HEAD, HEADS, 1, HEADS)?;
    taps.show(queue, "key", &k)?;
    let v = queue.take_blocks(&qkv, HEAD, 2 * HEADS, 1, HEADS)?;
    taps.show(queue, "value", &v)?;

    let a = queue.linear_bf16w_split(h, w("in_proj_a.weight")?, None)?;
    let decay = queue.delta_decay(&a, f("A_log")?, w("dt_bias")?)?;
    taps.show(queue, "decay", &decay)?;
    let b = queue.linear_bf16w_split(h, w("in_proj_b.weight")?, None)?;
    let beta = queue.sigmoid(&b)?;
    taps.show(queue, "beta", &beta)?;
    let out = queue.gated_delta(&q, &k, &v, &decay, &beta, HEAD)?;
    taps.show(queue, "recurrence", &out)?;

    // The gated norm, head by head: rmsnorm(out) * weight * silu(z).
    let z = queue.linear_bf16w_split(h, w("in_proj_z.weight")?, None)?;
    taps.show(queue, "z", &z)?;
    let width = HEADS * HEAD;
    let out = out.reshape(&[tokens * HEADS, HEAD])?;
    let z = z.reshape(&[tokens * HEADS, HEAD])?;
    let normed = queue.rmsnorm(&out, f("norm.weight")?, f64::from(EPS))?;
    let gated = queue.silu_mul(&z, &normed)?.reshape(&[tokens, width])?;
    taps.show(queue, "gated_norm", &gated)?;
    Ok(queue.linear_bf16w_split(&gated, w("out_proj.weight")?, None)?)
}
