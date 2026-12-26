//! What the manager needs to know about an element type once the type is
//! erased: the manager holds tensors of any type in one map, as
//! `Arc<Erased>` that is always an `Arc<Tensor<T>>`, plus the [`DTypeOps`]
//! table made when the tensor was registered.

use cutile::DTypeId;
use cutile::cuda_core::sys;
use cutile::prelude::*;
use std::any::{Any, TypeId};

/// A device tensor of some element type.
pub(crate) type Erased = dyn Any + Send + Sync;

type ReshapeFn = fn(Box<Erased>, &[usize]) -> Result<Arc<Erased>, Error>;

/// The operations on an erased tensor that depend on its element type.
#[derive(Clone, Copy)]
pub(crate) struct DTypeOps {
    /// The Rust type, which `tensor::<T>` compares: two types that shared a
    /// `DTypeId` could not be mixed up.
    pub type_id: TypeId,
    pub id: DTypeId,
    /// `size_of::<T>()`.
    pub elem_bytes: usize,
    /// The device address of the tensor's first element.
    pub device_ptr: fn(&Erased) -> sys::CUdeviceptr,
    /// The tensor's shape.
    pub shape: fn(&Erased) -> &[i32],
    /// Takes cutile's read access to the tensor for the submission of the
    /// context, as a kernel does for an input, so it is held until that
    /// submission completes. An error if work on another stream may still be
    /// writing the tensor.
    pub retain_read: fn(&Erased, &ExecutionContext) -> Result<(), DeviceError>,
    /// A 1-D tensor of this many elements, **not initialized**.
    ///
    /// # Safety
    /// The caller must write every element of the returned tensor, with work
    /// on the context's stream, before anything reads it. A tensor of a type
    /// such as `bool` is undefined behaviour to read with the wrong bytes.
    pub alloc: unsafe fn(&ExecutionContext, usize) -> Result<Box<Erased>, DeviceError>,
    /// Gives a 1-D tensor of this type the shape it had before it was spilled.
    pub reshape: ReshapeFn,
}

pub(crate) fn ops<T: DType>() -> DTypeOps {
    DTypeOps {
        type_id: TypeId::of::<T>(),
        id: T::DTYPE,
        elem_bytes: size_of::<T>(),
        device_ptr: |t| {
            t.downcast_ref::<Tensor<T>>()
                .expect("the entry holds a tensor of its own type")
                .device_pointer()
                .cu_deviceptr()
        },
        shape: |t| {
            t.downcast_ref::<Tensor<T>>()
                .expect("the entry holds a tensor of its own type")
                .shape()
        },
        retain_read: |t, ctx| {
            let tensor = t
                .downcast_ref::<Tensor<T>>()
                .expect("the entry holds a tensor of its own type");
            KernelInputStored::retain(&tensor, ctx)
        },
        alloc: |ctx, elements| {
            // SAFETY: `execute` is given the context it will run on. The
            // tensor is handed out uninitialized, and the contract of this
            // function pointer makes the caller initialize it before any read.
            let tensor = unsafe {
                Tensor::<T>::uninitialized(elements)
                    .execute(ctx)?
                    .assume_init()
            };
            Ok(Box::new(tensor))
        },
        reshape: |boxed, shape| {
            let tensor = *boxed
                .downcast::<Tensor<T>>()
                .unwrap_or_else(|_| unreachable!("the entry holds a tensor of its own type"));
            Ok(Arc::new(tensor.reshape(shape)?))
        },
    }
}
