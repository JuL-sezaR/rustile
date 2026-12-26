//! A linear layer: `x @ w^T + bias`, with `w` stored one row per output.

use crate::kernels::entries;
use crate::queue::allocate;
use crate::tiles::{LinearTiles, MAX_TILE_ELEMENTS};
use crate::{Float, KernelError, Queue, dims_2d, one_wait};
use cutile::half::bf16;
use cutile::prelude::*;

/// `y[i][j] = sum_p x[i][p] * w[j][p] + bias[j]`, with `x` of shape `[m, k]`,
/// `w` of shape `[n, k]` (one row per output, as weight files store it),
/// `bias` of shape `[n]` and the result `[m, n]`. BF16 or F32 input gives F32
/// output and takes an F32 bias; F64 gives F64. The tile is
/// [`LinearTiles::for_shape`].
///
/// With `bias: None` a zero bias is allocated for the call; a caller who
/// minds can allocate one and pass it.
pub fn linear<E: Float>(
    x: &Tensor<E>,
    w: &Tensor<E>,
    bias: Option<&Tensor<E::Out>>,
) -> Result<Tensor<E::Out>, KernelError> {
    let (m, k, n) = check(x, w, bias)?;
    let tiles = LinearTiles::for_shape(m, k, n)?;
    let mut y = allocate::<E::Out>(&[m, n])?;
    linear_into(&mut y, x, w, bias, tiles)?;
    Ok(y)
}

/// Like [`linear`], writing into `y`, which must have shape `[m, n]`, with
/// the tile chosen by the caller. Every element of `y` is overwritten and
/// none is read.
pub fn linear_into<E: Float>(
    y: &mut Tensor<E::Out>,
    x: &Tensor<E>,
    w: &Tensor<E>,
    bias: Option<&Tensor<E::Out>>,
    tiles: LinearTiles,
) -> Result<(), KernelError> {
    let (m, _, n) = check(x, w, bias)?;
    check_tiles(tiles)?;
    if y.shape() != [m as i32, n as i32] {
        return Err(KernelError::shape(format!(
            "y has shape {:?}, expected [{m}, {n}]",
            y.shape()
        )));
    }
    match bias {
        Some(b) => E::launch_linear(y, x, w, b, tiles),
        None => {
            let zero = api::zeros::<E::Out>(&[n]).sync()?;
            E::launch_linear(y, x, w, &zero, tiles)
        }
    }
}

/// [`linear`] with F32 input and BF16 weights, which the kernel converts to
/// F32 a tile at a time, so no F32 copy of the weight is ever made. F32
/// output and bias. With `bias: None` no bias is allocated or added.
pub fn linear_bf16w(
    x: &Tensor<f32>,
    w: &Tensor<bf16>,
    bias: Option<&Tensor<f32>>,
) -> Result<Tensor<f32>, KernelError> {
    one_wait(|queue| queue.linear_bf16w(x, w, bias))
}

/// [`linear_bf16w`] computed with three BF16 products instead of one F32
/// product, on the tensor cores. Same shapes, checks and F32 output, and
/// results within the same limit of the exact ones, but not the same bits.
///
/// The weights must be finite: with an `inf` or a NaN weight a result can be
/// NaN where [`linear_bf16w`] gives `inf`. The limit is held by tests, not by
/// a proof: the accumulation of the tensor cores is not documented.
pub fn linear_bf16w_split(
    x: &Tensor<f32>,
    w: &Tensor<bf16>,
    bias: Option<&Tensor<f32>>,
) -> Result<Tensor<f32>, KernelError> {
    one_wait(|queue| queue.linear_bf16w_split(x, w, bias))
}

impl<'env> Queue<'env> {
    /// [`linear_bf16w_split`] on this queue.
    pub fn linear_bf16w_split(
        &mut self,
        x: &Tensor<f32>,
        w: &'env Tensor<bf16>,
        bias: Option<&'env Tensor<f32>>,
    ) -> Result<Tensor<f32>, KernelError> {
        let (m, k, n) = check(x, w, bias)?;
        let t = LinearTiles::for_shape(m, k, n)?;
        let mut y = self.output::<f32>(&[m, n])?;
        let generics = vec![t.bm.to_string(), t.bn.to_string(), t.bk.to_string()];
        let out = (&mut y).partition([t.bm, t.bn]);
        match bias {
            Some(b) => {
                self.run(entries::linear_split(out, x, w, b).generics(generics))?;
            }
            None => {
                self.run(entries::linear_split_no_bias(out, x, w).generics(generics))?;
            }
        }
        Ok(y)
    }

    /// [`linear_bf16w`] on this queue.
    pub fn linear_bf16w(
        &mut self,
        x: &Tensor<f32>,
        w: &'env Tensor<bf16>,
        bias: Option<&'env Tensor<f32>>,
    ) -> Result<Tensor<f32>, KernelError> {
        let (m, k, n) = check(x, w, bias)?;
        let t = LinearTiles::for_shape(m, k, n)?;
        let mut y = self.output::<f32>(&[m, n])?;
        let generics = vec![
            bf16::DTYPE.as_str().to_string(),
            t.bm.to_string(),
            t.bn.to_string(),
            t.bk.to_string(),
        ];
        let out = (&mut y).partition([t.bm, t.bn]);
        match bias {
            Some(b) => {
                self.run(entries::linear_mixed_f32(out, x, w, b).generics(generics))?;
            }
            None => {
                self.run(entries::linear_mixed_f32_no_bias(out, x, w).generics(generics))?;
            }
        }
        Ok(y)
    }
}

/// `x` is `[m, k]`, `w` is `[n, k]` and `bias` is `[n]`, all non-empty;
/// returns `(m, k, n)`.
fn check<X: DType, W: DType, B: DType>(
    x: &Tensor<X>,
    w: &Tensor<W>,
    bias: Option<&Tensor<B>>,
) -> Result<(usize, usize, usize), KernelError> {
    let (m, k) = dims_2d("x", x.shape())?;
    let (n, kw) = dims_2d("w", w.shape())?;
    if kw != k {
        return Err(KernelError::shape(format!(
            "w has {kw} columns and x has {k}: w must be [n, k] for x of [m, k]"
        )));
    }
    if let Some(b) = bias {
        match b.shape() {
            [len] if *len as usize == n => {}
            [len] => {
                return Err(KernelError::shape(format!(
                    "bias has {len} elements, expected {n}, one per row of w"
                )));
            }
            other => {
                return Err(KernelError::shape(format!(
                    "bias must be 1-D, got shape {other:?}"
                )));
            }
        }
    }
    // Rejects empty and oversized dimensions.
    LinearTiles::for_shape(m, k, n)?;
    Ok((m, k, n))
}

fn check_tiles(t: LinearTiles) -> Result<(), KernelError> {
    for (name, v) in [("bm", t.bm), ("bn", t.bn), ("bk", t.bk)] {
        if !v.is_power_of_two() {
            return Err(KernelError::shape(format!(
                "tile {name} = {v} is not a power of two"
            )));
        }
    }
    for (name, a, b) in [
        ("output", t.bm, t.bn),
        ("x operand", t.bm, t.bk),
        ("w operand", t.bn, t.bk),
    ] {
        if a.saturating_mul(b) > MAX_TILE_ELEMENTS {
            return Err(KernelError::shape(format!(
                "the linear {name} tile [{a}, {b}] would exceed {MAX_TILE_ELEMENTS} elements"
            )));
        }
    }
    Ok(())
}

pub(crate) fn launch_f32<E: DType>(
    y: &mut Tensor<f32>,
    x: &Tensor<E>,
    w: &Tensor<E>,
    b: &Tensor<f32>,
    t: LinearTiles,
) -> Result<(), KernelError> {
    entries::linear_f32((&mut *y).partition([t.bm, t.bn]), x, w, b)
        .generics(vec![
            E::DTYPE.as_str().to_string(),
            t.bm.to_string(),
            t.bn.to_string(),
            t.bk.to_string(),
        ])
        .sync()?;
    Ok(())
}

pub(crate) fn launch_f64(
    y: &mut Tensor<f64>,
    x: &Tensor<f64>,
    w: &Tensor<f64>,
    b: &Tensor<f64>,
    t: LinearTiles,
) -> Result<(), KernelError> {
    entries::linear_f64((&mut *y).partition([t.bm, t.bn]), x, w, b)
        .generics(vec![t.bm.to_string(), t.bn.to_string(), t.bk.to_string()])
        .sync()?;
    Ok(())
}
