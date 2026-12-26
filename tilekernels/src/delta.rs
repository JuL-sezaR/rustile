//! What linear attention (the gated delta rule) needs besides linear layers
//! and a norm: a causal depthwise convolution, the decay gate and the
//! recurrence. F32 on 2-D `[tokens, columns]` tensors, except the weights
//! that are stored in BF16.

use crate::kernels::entries;
use crate::{KernelError, Queue, dims_2d, one_wait, tiles};
use cutile::half::bf16;
use cutile::prelude::*;
use cutile::tile_kernel::CompileOptions;

/// Columns a block of the convolution holds.
const CONV_COLUMNS: usize = 64;

/// A causal depthwise convolution along the tokens, then SiLU: `x` is
/// `[tokens, channels]` and `w` `[channels, 1, width]`, as PyTorch stores a
/// depthwise `Conv1d`. `w[c][0][width - 1]` weighs the current token, and the
/// tokens before the first are zero. No bias.
///
/// The kernel works through the tokens in blocks of `BT` rows, `BT` being
/// [`tiles::sequence_blocks`] of `tokens`: `tokens` is at most
/// [`tiles::MAX_SEQUENCE`]. A block reads only the one before it, so `width`
/// is at most `BT + 1`.
///
/// An `inf` or NaN in `x` reaches only its own channel, in the rows whose
/// window holds it, and there the result is NaN (an `inf` does not stay
/// `inf`). Earlier rows and other channels are unaffected.
pub fn causal_conv_silu(x: &Tensor<f32>, w: &Tensor<bf16>) -> Result<Tensor<f32>, KernelError> {
    one_wait(|queue| queue.causal_conv_silu(x, w))
}

/// The gated delta rule's decay, per token and head:
/// `exp(-exp(a_log[h]) * softplus(a[t][h] + dt_bias[h]))`, with `a`
/// `[tokens, heads]` and `a_log`, `dt_bias` `[heads]`.
pub fn delta_decay(
    a: &Tensor<f32>,
    a_log: &Tensor<f32>,
    dt_bias: &Tensor<bf16>,
) -> Result<Tensor<f32>, KernelError> {
    one_wait(|queue| queue.delta_decay(a, a_log, dt_bias))
}

/// The gated delta rule over a whole sequence: `q`, `k`, `v` are
/// `[tokens, heads * head_dim]`, `decay` and `beta` `[tokens, heads]`.
///
/// q and k are divided by `sqrt(sum(x^2) + 1e-6)` per head, and q then by
/// `sqrt(head_dim)`. Each head keeps a `[head_dim, head_dim]` state `S`, zero
/// before the first token, and for each token in order:
/// `S *= decay`, `S += k ((v - S^T k) * beta)^T`, `out = S^T q`.
///
/// One block per head steps through the tokens, in tiles of
/// [`tiles::sequence_blocks`] of them, carrying the head's state from tile to
/// tile. `head_dim` is a power of two up to [`tiles::MAX_DELTA_HEAD`] and
/// `tokens` at most [`tiles::MAX_SEQUENCE`].
///
/// An `inf` or NaN in a token's `q` spoils that token's output for its head.
/// One in `k` or `v` goes into the state and so into that token and every
/// later one (all of the head for `k`, its own column for `v`). Earlier
/// tokens and other heads are unaffected.
pub fn gated_delta(
    q: &Tensor<f32>,
    k: &Tensor<f32>,
    v: &Tensor<f32>,
    decay: &Tensor<f32>,
    beta: &Tensor<f32>,
    head_dim: usize,
) -> Result<Tensor<f32>, KernelError> {
    one_wait(|queue| queue.gated_delta(q, k, v, decay, beta, head_dim))
}

impl<'env> Queue<'env> {
    /// [`causal_conv_silu`] on this queue.
    pub fn causal_conv_silu(
        &mut self,
        x: &Tensor<f32>,
        w: &'env Tensor<bf16>,
    ) -> Result<Tensor<f32>, KernelError> {
        let (tokens, channels) = dims_2d("x", x.shape())?;
        let width = match w.shape() {
            [c, 1, width] if *c as usize == channels && *width > 0 => *width as usize,
            other => {
                return Err(KernelError::shape(format!(
                    "the weight must be [{channels}, 1, width], got {other:?}"
                )));
            }
        };
        let bt = tiles::sequence_blocks(tokens)?;
        if width > bt + 1 {
            return Err(KernelError::shape(format!(
                "a window of {width} tokens is over the limit of {} for {tokens} tokens",
                bt + 1
            )));
        }
        let (_, bc) = tiles::elementwise_tiles(tokens, channels.min(CONV_COLUMNS))?;
        let mut y = self.output::<f32>(&[tokens, channels])?;
        self.run(
            entries::causal_conv_silu((&mut y).partition([bt, bc]), x, w).generics(vec![
                bf16::DTYPE.as_str().to_string(),
                bt.to_string(),
                bc.to_string(),
            ]),
        )?;
        Ok(y)
    }

    /// [`delta_decay`] on this queue.
    pub fn delta_decay(
        &mut self,
        a: &Tensor<f32>,
        a_log: &'env Tensor<f32>,
        dt_bias: &'env Tensor<bf16>,
    ) -> Result<Tensor<f32>, KernelError> {
        let (tokens, heads) = dims_2d("a", a.shape())?;
        if a_log.shape() != [heads as i32] || dt_bias.shape() != [heads as i32] {
            return Err(KernelError::shape(format!(
                "a_log and dt_bias must be [{heads}], got {:?} and {:?}",
                a_log.shape(),
                dt_bias.shape()
            )));
        }
        let (bm, bn) = tiles::elementwise_tiles(tokens, heads)?;
        let mut y = self.output::<f32>(&[tokens, heads])?;
        self.run(
            entries::delta_decay((&mut y).partition([bm, bn]), a, a_log, dt_bias).generics(vec![
                bf16::DTYPE.as_str().to_string(),
                bm.to_string(),
                bn.to_string(),
            ]),
        )?;
        Ok(y)
    }

    /// [`gated_delta`] on this queue.
    pub fn gated_delta(
        &mut self,
        q: &Tensor<f32>,
        k: &Tensor<f32>,
        v: &Tensor<f32>,
        decay: &Tensor<f32>,
        beta: &Tensor<f32>,
        head_dim: usize,
    ) -> Result<Tensor<f32>, KernelError> {
        let (tokens, cols) = dims_2d("q", q.shape())?;
        if k.shape() != q.shape() || v.shape() != q.shape() {
            return Err(KernelError::shape(format!(
                "q, k and v must have one shape, got {:?}, {:?} and {:?}",
                q.shape(),
                k.shape(),
                v.shape()
            )));
        }
        tiles::check_head("head_dim", head_dim, tiles::MAX_DELTA_HEAD)?;
        if cols % head_dim != 0 {
            return Err(KernelError::shape(format!(
                "{cols} columns are not whole heads of {head_dim}"
            )));
        }
        let heads = cols / head_dim;
        let gates = [tokens as i32, heads as i32];
        if decay.shape() != gates || beta.shape() != gates {
            return Err(KernelError::shape(format!(
                "decay and beta must be [{tokens}, {heads}], got {:?} and {:?}",
                decay.shape(),
                beta.shape()
            )));
        }
        let bt = tiles::sequence_blocks(tokens)?;
        let mut y = self.output::<f32>(&[tokens, cols])?;
        // Without device debug information, which cutile adds in a debug profile:
        // `ptxas` then takes about 4 GiB of host memory for this kernel, once per
        // new mix of shapes.
        let options = CompileOptions::new().device_debug(false);
        self.run(
            entries::gated_delta(
                // The token axis is owned: one block per head, over all its tiles.
                (&mut y)
                    .partition([bt, head_dim])
                    .map([OWNED, 1], heads as u32),
                q,
                k,
                v,
                decay,
                beta,
                1e-6,
                1.0 / (head_dim as f32).sqrt(),
            )
            .generics(vec![
                bt.to_string(),
                head_dim.to_string(),
                OWNED.to_string(),
                "1".to_string(),
            ])
            .compile_options(options),
        )?;
        Ok(y)
    }
}
