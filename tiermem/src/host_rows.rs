//! Reading rows of a tensor from its copy in host memory, without the device.

use crate::{Location, Manager, TensorId, TierError};
use cutile::prelude::*;
use std::mem::MaybeUninit;

impl Manager {
    /// Copies rows of a tensor's first dimension from its copy in host
    /// memory: the elements of `rows[0]`, then those of `rows[1]`, and so on,
    /// each row in row-major order. Rows may repeat and come in any order.
    /// The rows of a rank-1 tensor are its elements.
    ///
    /// Returns `None` if the tensor has no valid host copy right now: it is on
    /// the device and has never been copied to the host, was written to since
    /// ([`Manager::tensor_mut`]) or lost its clean copy to stay under
    /// [`Config::host_limit_bytes`](crate::Config::host_limit_bytes); it is
    /// being written back; or it is rebuilt rather than spilled. A copy made
    /// by [`Manager::write_back`] counts once the manager has noticed that it
    /// finished, which evicting the tensor does. A tensor whose reload is in
    /// flight still has its copy.
    ///
    /// Nothing is moved and no copy is waited for, and the call changes no
    /// state: not the stats, the trace or the eviction order.
    ///
    /// Returns [`TierError::UnknownTensor`] or [`TierError::WrongDType`] as
    /// [`Manager::tensor`] does, and [`TierError::InvalidArgument`] for a
    /// tensor of rank 0, a row past the end of the first dimension, or rows
    /// that hold more elements than `usize` can count. None of these depends
    /// on where the tensor is.
    pub fn host_rows<T: DType>(
        &self,
        id: TensorId,
        rows: &[usize],
    ) -> Result<Option<Vec<T>>, TierError> {
        let entry = self.typed_entry::<T>(id)?;
        let Some((&count, inner)) = entry.shape.split_first() else {
            return Err(TierError::InvalidArgument(format!(
                "tensor {id:?} has rank 0, so it has no rows"
            )));
        };
        if let Some(&row) = rows.iter().find(|&&row| row >= count) {
            return Err(TierError::InvalidArgument(format!(
                "row {row} of tensor {id:?} is out of range: it has {count} rows"
            )));
        }
        // Rows may repeat, so this can be more than the tensor holds.
        let size = inner
            .iter()
            .try_fold(1usize, |n, &d| n.checked_mul(d))
            .and_then(|row_len| Some((row_len, rows.len().checked_mul(row_len)?)));
        let Some((row_len, len)) = size else {
            return Err(TierError::InvalidArgument(format!(
                "{} rows of tensor {id:?} are too many elements to hold",
                rows.len()
            )));
        };
        let host = match &entry.location {
            Location::Host(host) => Some(host),
            _ => entry.clean_copy.as_ref(),
        };
        let Some(host) = host else {
            return Ok(None);
        };

        let row_bytes = row_len * size_of::<T>();
        // The bound that the copies below rely on.
        assert_eq!(host.bytes(), count * row_bytes, "the host copy's size");
        let mut out = Vec::<T>::with_capacity(len);
        // A host block is not aligned for `T`, so it is only read as bytes.
        let src = host.as_ptr::<MaybeUninit<u8>>().cast_const();
        let dst = out.as_mut_ptr().cast::<MaybeUninit<u8>>();
        for (i, &row) in rows.iter().enumerate() {
            // SAFETY: the block holds `count` rows of `row_bytes` bytes
            // (asserted above) and `row < count`, so the source range is
            // inside it. `out` has room for `rows.len()` rows and
            // `i < rows.len()`, so the destination range is inside its
            // allocation, which is new and so overlaps nothing. Nothing writes
            // or moves the block while `self` is borrowed: that takes
            // `&mut self`, and a reload in flight only reads it. Bytes need no
            // alignment, and `MaybeUninit<u8>` no initialized value.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src.add(row * row_bytes),
                    dst.add(i * row_bytes),
                    row_bytes,
                )
            };
        }
        // SAFETY: the loop filled all `len` elements. A block is a tensor's
        // host copy only once all of it has been written, from a `&[T]` or
        // by the device, and under `DType`'s contract every byte sequence the
        // device can produce is a valid `T`.
        unsafe { out.set_len(len) };
        Ok(Some(out))
    }
}
