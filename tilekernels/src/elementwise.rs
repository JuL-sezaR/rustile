//! Elementwise operations on F32 tensors of one 2-D shape.

use crate::kernels::entries;
use crate::{KernelError, dims_2d, tiles};
use cutile::prelude::*;

/// A new output for `a` and `b`, and the tile for it.
fn output(a: &Tensor<f32>, b: &Tensor<f32>) -> Result<(Tensor<f32>, usize, usize), KernelError> {
    let (rows, cols) = dims_2d("a", a.shape())?;
    if b.shape() != a.shape() {
        return Err(KernelError::shape(format!(
            "the operands have shapes {:?} and {:?}",
            a.shape(),
            b.shape()
        )));
    }
    let (bm, bn) = tiles::elementwise_tiles(rows, cols)?;
    Ok((api::zeros::<f32>(&[rows, cols]).sync()?, bm, bn))
}

/// `y = silu(gate) * up`, with `silu(x) = x * sigmoid(x)`: the middle of a
/// SwiGLU MLP, and the gate of ARC's linear-attention norm.
pub fn silu_mul(gate: &Tensor<f32>, up: &Tensor<f32>) -> Result<Tensor<f32>, KernelError> {
    let (mut y, bm, bn) = output(gate, up)?;
    entries::silu_mul((&mut y).partition([bm, bn]), gate, up)
        .generics(vec![bm.to_string(), bn.to_string()])
        .sync()?;
    Ok(y)
}

/// `y = x * sigmoid(gate)`: the output gate of ARC's full attention.
pub fn sigmoid_mul(x: &Tensor<f32>, gate: &Tensor<f32>) -> Result<Tensor<f32>, KernelError> {
    let (mut y, bm, bn) = output(x, gate)?;
    entries::sigmoid_mul((&mut y).partition([bm, bn]), x, gate)
        .generics(vec![bm.to_string(), bn.to_string()])
        .sync()?;
    Ok(y)
}

/// `y = sigmoid(x)`: the delta rule's write gate.
pub fn sigmoid(x: &Tensor<f32>) -> Result<Tensor<f32>, KernelError> {
    let (mut y, bm, bn) = output(x, x)?;
    entries::sigmoid((&mut y).partition([bm, bn]), x)
        .generics(vec![bm.to_string(), bn.to_string()])
        .sync()?;
    Ok(y)
}

/// `y = max(x, 0)`: the activation between the two linear layers of ARC's
/// signal heads (inferred from Rayline's goldens, not published; see
/// `docs/design/arc-forward.md`). A NaN stays NaN and `-inf` becomes 0.
pub fn relu(x: &Tensor<f32>) -> Result<Tensor<f32>, KernelError> {
    let (mut y, bm, bn) = output(x, x)?;
    entries::relu((&mut y).partition([bm, bn]), x)
        .generics(vec![bm.to_string(), bn.to_string()])
        .sync()?;
    Ok(y)
}

/// `y[i][j] = (x[i][j] - mean[j]) / scale[j]` for `x` of shape `[rows, cols]`
/// and `mean` and `scale` of shape `[cols]`: the standardization at the start
/// of each of ARC's signal heads. A zero scale gives infinity or NaN; nothing
/// replaces it.
pub fn standardize(
    x: &Tensor<f32>,
    mean: &Tensor<f32>,
    scale: &Tensor<f32>,
) -> Result<Tensor<f32>, KernelError> {
    let (_, cols) = dims_2d("x", x.shape())?;
    for (name, v) in [("mean", mean), ("scale", scale)] {
        if v.shape() != [cols as i32] {
            return Err(KernelError::shape(format!(
                "{name} has shape {:?}, but x has {cols} columns",
                v.shape()
            )));
        }
    }
    let (mut y, bm, bn) = output(x, x)?;
    entries::standardize((&mut y).partition([bm, bn]), x, mean, scale)
        .generics(vec![bm.to_string(), bn.to_string()])
        .sync()?;
    Ok(y)
}

/// `y = a + b`: a residual connection.
pub fn add(a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, KernelError> {
    let (mut y, bm, bn) = output(a, b)?;
    entries::add((&mut y).partition([bm, bn]), a, b)
        .generics(vec![bm.to_string(), bn.to_string()])
        .sync()?;
    Ok(y)
}
