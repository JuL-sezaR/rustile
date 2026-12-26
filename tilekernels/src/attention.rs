//! What full attention needs besides a linear layer and a norm: splitting
//! columns into heads, rotary positions, and the attention itself. All F32
//! on 2-D `[tokens, columns]` tensors, with a head's columns next to each
//! other.

use crate::kernels::entries;
use crate::{KernelError, Queue, dims_2d, one_wait, tiles};
use cutile::prelude::*;
use cutile::tile_kernel::CompileOptions;

/// Row by row, the `count` blocks of `width` columns of `x` that start at
/// block `first` and are `step` blocks apart. `width` is a power of two up to
/// [`tiles::MAX_HEAD`] and every block taken lies inside `x`.
pub fn take_blocks(
    x: &Tensor<f32>,
    width: usize,
    first: usize,
    step: usize,
    count: usize,
) -> Result<Tensor<f32>, KernelError> {
    one_wait(|queue| queue.take_blocks(x, width, first, step, count))
}

/// Rotates pairs of columns within heads: for `x` of `[tokens, heads * dim]`
/// and `cos`, `sin` of `[tokens, dim]`,
/// `y[d] = x[d] * cos[d] + x[d ^ half] * sin[d]` in every head.
///
/// This is rotary position embedding when the caller builds the tables: the
/// signs go into `sin`, and columns that do not turn get `cos = 1` and
/// `sin = 0`. `half` is a power of two up to [`tiles::MAX_HEAD`] and `dim` a
/// multiple of `2 * half`.
pub fn rotate_pairs(
    x: &Tensor<f32>,
    cos: &Tensor<f32>,
    sin: &Tensor<f32>,
    half: usize,
) -> Result<Tensor<f32>, KernelError> {
    one_wait(|queue| queue.rotate_pairs(x, cos, sin, half))
}

/// Causal attention with grouped key/value heads: `q` is
/// `[tokens, heads * head_dim]`, `k` and `v` are
/// `[tokens, kv_heads * head_dim]`, and query head `h` reads key/value head
/// `h / (heads / kv_heads)`. Each token's output is
/// `softmax_j<=i(q_i · k_j / sqrt(head_dim)) @ v`.
///
/// One block takes [`tiles::sequence_blocks`] of `tokens` queries of one head
/// and walks the keys that many tokens at a time with a running softmax, so
/// the work grows with the square of `tokens`, which is at most
/// [`tiles::MAX_SEQUENCE`]. `head_dim` is a power of two up to
/// [`tiles::MAX_HEAD`] and `heads` a multiple of `kv_heads`.
///
/// An `inf` or NaN in a token's `q` spoils that token's row for its head. One
/// in `k` or `v` spoils the rows from that token on for the heads that read
/// it, and an `inf` in `v` comes out as NaN. Earlier tokens are unaffected.
pub fn grouped_causal_attention(
    q: &Tensor<f32>,
    k: &Tensor<f32>,
    v: &Tensor<f32>,
    head_dim: usize,
) -> Result<Tensor<f32>, KernelError> {
    one_wait(|queue| queue.grouped_causal_attention(q, k, v, head_dim))
}

impl Queue<'_> {
    /// [`take_blocks`] on this queue.
    pub fn take_blocks(
        &mut self,
        x: &Tensor<f32>,
        width: usize,
        first: usize,
        step: usize,
        count: usize,
    ) -> Result<Tensor<f32>, KernelError> {
        let (rows, cols) = dims_2d("x", x.shape())?;
        tiles::check_head("width", width, tiles::MAX_HEAD)?;
        let end = count
            .checked_sub(1)
            .and_then(|last| last.checked_mul(step))
            .and_then(|span| span.checked_add(first)?.checked_add(1))
            .and_then(|blocks| blocks.checked_mul(width));
        match end {
            Some(end) if end <= cols => {}
            _ => {
                return Err(KernelError::shape(format!(
                    "{count} blocks of {width} from block {first}, {step} apart, \
                     do not lie inside {cols} columns"
                )));
            }
        }
        // With `step = 0` the blocks lie inside `x` however many there are.
        let out_cols = count.checked_mul(width).ok_or_else(|| {
            KernelError::shape(format!("{count} blocks of {width} are too many columns"))
        })?;
        let (bm, _) = tiles::elementwise_tiles(rows, width)?;
        let mut y = self.output::<f32>(&[rows, out_cols])?;
        self.run(
            entries::take_blocks(
                (&mut y).partition([bm, width]),
                x,
                first as i32,
                step as i32,
            )
            .generics(vec![bm.to_string(), width.to_string()]),
        )?;
        Ok(y)
    }

    /// [`rotate_pairs`] on this queue.
    pub fn rotate_pairs(
        &mut self,
        x: &Tensor<f32>,
        cos: &Tensor<f32>,
        sin: &Tensor<f32>,
        half: usize,
    ) -> Result<Tensor<f32>, KernelError> {
        let (rows, cols) = dims_2d("x", x.shape())?;
        let (cos_rows, dim) = dims_2d("cos", cos.shape())?;
        tiles::check_head("half", half, tiles::MAX_HEAD)?;
        if sin.shape() != cos.shape() || cos_rows != rows {
            return Err(KernelError::shape(format!(
                "cos and sin must both be [{rows}, dim], got {:?} and {:?}",
                cos.shape(),
                sin.shape()
            )));
        }
        if dim == 0 || dim % (2 * half) != 0 || cols % dim != 0 {
            return Err(KernelError::shape(format!(
                "{cols} columns must be heads of dim = {dim}, a multiple of {}",
                2 * half
            )));
        }
        let (bm, _) = tiles::elementwise_tiles(rows, half)?;
        let mut y = self.output::<f32>(&[rows, cols])?;
        self.run(
            entries::rotate_pairs(
                (&mut y).partition([bm, half]),
                x,
                cos,
                sin,
                (dim / half) as i32,
            )
            .generics(vec![bm.to_string(), half.to_string()]),
        )?;
        Ok(y)
    }

    /// [`grouped_causal_attention`] on this queue.
    pub fn grouped_causal_attention(
        &mut self,
        q: &Tensor<f32>,
        k: &Tensor<f32>,
        v: &Tensor<f32>,
        head_dim: usize,
    ) -> Result<Tensor<f32>, KernelError> {
        let (tokens, q_cols) = dims_2d("q", q.shape())?;
        let (k_tokens, k_cols) = dims_2d("k", k.shape())?;
        tiles::check_head("head_dim", head_dim, tiles::MAX_HEAD)?;
        if k_tokens != tokens || v.shape() != k.shape() {
            return Err(KernelError::shape(format!(
                "k and v must both be [{tokens}, kv_heads * {head_dim}], got {:?} and {:?}",
                k.shape(),
                v.shape()
            )));
        }
        if q_cols % head_dim != 0 || k_cols % head_dim != 0 || k_cols == 0 {
            return Err(KernelError::shape(format!(
                "q has {q_cols} columns and k {k_cols}: both must be whole heads of {head_dim}"
            )));
        }
        let (heads, kv_heads) = (q_cols / head_dim, k_cols / head_dim);
        if heads % kv_heads != 0 {
            return Err(KernelError::shape(format!(
                "{heads} query heads do not divide over {kv_heads} key/value heads"
            )));
        }
        let bt = tiles::sequence_blocks(tokens)?;
        let mut y = self.output::<f32>(&[tokens, q_cols])?;
        // In a debug profile cutile compiles kernels with device debug
        // information and no optimisation. For this one, with its loop over the
        // key blocks, `ptxas` then takes over 12 GiB of host memory (about 3 GiB
        // without), so it is always compiled without.
        let options = CompileOptions::new().device_debug(false);
        self.run(
            entries::causal_attention(
                (&mut y).partition([bt, head_dim]),
                q,
                k,
                v,
                (heads / kv_heads) as i32,
                1.0 / (head_dim as f32).sqrt(),
            )
            .generics(vec![bt.to_string(), head_dim.to_string()])
            .compile_options(options),
        )?;
        Ok(y)
    }
}
