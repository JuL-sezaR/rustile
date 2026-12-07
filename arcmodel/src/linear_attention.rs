//! Linear attention (layers 0 to 2, 4 to 6 and 8 to 10): a gated delta rule
//! with 16 heads of 128, after a causal convolution of width 4.

use cutile::half::bf16;
use cutile::prelude::*;
use tiermem::Manager;
use tilekernels::{
    causal_conv_silu, delta_decay, gated_delta, linear_bf16w, rmsnorm, sigmoid, silu_mul,
    take_blocks,
};
use weights::arc::ArcWeights;

use crate::{EPS, ModelError, Tap, layer_weight};

const HEADS: usize = 16;
const HEAD: usize = 128;

/// The linear attention of a resident layer on its normed input `h`,
/// `[tokens, 1024]`.
pub(crate) fn resident(
    mgr: &Manager,
    arc: &ArcWeights,
    layer: usize,
    h: &Tensor<f32>,
    tap: Tap<'_>,
) -> Result<Tensor<f32>, ModelError> {
    let id = |name: &str| layer_weight(arc, layer, &format!("linear_attn.{name}"));
    let w = |name: &str| -> Result<&Tensor<bf16>, ModelError> { Ok(mgr.tensor(id(name)?)?) };
    // `A_log` and the gated norm's weight are the layer's two F32 tensors.
    let f = |name: &str| -> Result<&Tensor<f32>, ModelError> { Ok(mgr.tensor(id(name)?)?) };
    let tokens = h.shape()[0] as usize;

    let qkv = linear_bf16w(h, w("in_proj_qkv.weight")?, None)?;
    tap("qkv_proj", &qkv);
    let qkv = causal_conv_silu(&qkv, w("conv1d.weight")?)?;
    // 16 heads of q, then 16 of k, then 16 of v.
    let q = take_blocks(&qkv, HEAD, 0, 1, HEADS)?;
    tap("query", &q);
    let k = take_blocks(&qkv, HEAD, HEADS, 1, HEADS)?;
    tap("key", &k);
    let v = take_blocks(&qkv, HEAD, 2 * HEADS, 1, HEADS)?;
    tap("value", &v);

    let a = linear_bf16w(h, w("in_proj_a.weight")?, None)?;
    let decay = delta_decay(&a, f("A_log")?, w("dt_bias")?)?;
    tap("decay", &decay);
    let beta = sigmoid(&linear_bf16w(h, w("in_proj_b.weight")?, None)?)?;
    tap("beta", &beta);
    let out = gated_delta(&q, &k, &v, &decay, &beta, HEAD)?;
    tap("recurrence", &out);

    // The gated norm, head by head: rmsnorm(out) * weight * silu(z).
    let z = linear_bf16w(h, w("in_proj_z.weight")?, None)?;
    tap("z", &z);
    let width = HEADS * HEAD;
    let out = out.reshape(&[tokens * HEADS, HEAD])?;
    let z = z.reshape(&[tokens * HEADS, HEAD])?;
    let normed = rmsnorm(&out, f("norm.weight")?, f64::from(EPS))?;
    let gated = silu_mul(&z, &normed)?.reshape(&[tokens, width])?;
    tap("gated_norm", &gated);
    Ok(linear_bf16w(&gated, w("out_proj.weight")?, None)?)
}
