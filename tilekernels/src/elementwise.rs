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

/// `y = a + b`: a residual connection.
pub fn add(a: &Tensor<f32>, b: &Tensor<f32>) -> Result<Tensor<f32>, KernelError> {
    let (mut y, bm, bn) = output(a, b)?;
    entries::add((&mut y).partition([bm, bn]), a, b)
        .generics(vec![bm.to_string(), bn.to_string()])
        .sync()?;
    Ok(y)
}
