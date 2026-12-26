//! Kernels run on one stream and waited for once.

use std::marker::PhantomData;

use cutile::api;
use cutile::cuda_async::device_context::with_default_device_policy;
use cutile::cuda_async::device_operation::{ExecutionContext, value};
use cutile::prelude::*;

use crate::KernelError;
use crate::testing::{self, Mode};

/// Runs `body`, whose kernels go through the [`Queue`] it is given, on one
/// stream, and waits for them once before returning: on success, on an error
/// and on a panic. An error of the body comes first; a result is never handed
/// out if the wait failed.
///
/// Inside `body` a tensor the queue has written cannot be read on the host
/// until [`Queue::wait`]: cutile refuses an access of it from another stream.
/// A wrapper called there instead of the queue's method runs on a stream of
/// its own and is refused the same way, unless the scheduler happens to give
/// it the queue's stream, where it runs in order.
///
/// **Wait before giving a result to a `tiermem` manager.** Its copy to the
/// host takes cutile's read access, so until the wait a copy of the result,
/// to evict it or to write it back, fails with `TierError::Device` and leaves
/// it resident. Code that copies from a tensor's pointer by itself is not
/// refused: waiting first is then its caller's responsibility.
///
/// A weight is borrowed until the wait, so what owns it cannot be changed
/// while a kernel may still read it:
///
/// ```no_run
/// # use cutile::half::bf16;
/// # use cutile::prelude::Tensor;
/// # use tilekernels::{KernelError, one_wait};
/// fn run(x: &Tensor<f32>, weights: &mut Vec<Tensor<bf16>>) -> Result<(), KernelError> {
///     one_wait(|q| {
///         q.linear_bf16w(x, &weights[0], None)?;
///         Ok::<_, KernelError>(())
///     })?;
///     weights.clear();
///     Ok(())
/// }
/// ```
///
/// Changing the owner between a launch and the wait does not compile:
///
/// ```compile_fail
/// # use cutile::half::bf16;
/// # use cutile::prelude::Tensor;
/// # use tilekernels::{KernelError, one_wait};
/// fn run(x: &Tensor<f32>, weights: &mut Vec<Tensor<bf16>>) -> Result<(), KernelError> {
///     one_wait(|q| {
///         q.linear_bf16w(x, &weights[0], None)?;
///         weights.clear();
///         Ok::<_, KernelError>(())
///     })?;
///     Ok(())
/// }
/// ```
pub fn one_wait<'env, T, E: From<KernelError>>(
    body: impl FnOnce(&mut Queue<'env>) -> Result<T, E>,
) -> Result<T, E> {
    let mut queue = Queue::new()?;
    let out = body(&mut queue);
    let waited = queue.wait();
    let out = out?;
    waited?;
    Ok(out)
}

/// One stream that kernels are submitted to without waiting in between; see
/// [`one_wait`], the only way to get one. Its methods are the kernel wrappers
/// of the same names, with the same checks and results, except that the
/// result is only complete once the queue has been waited for.
///
/// Weights are borrowed for `'env`, which lasts until the final wait. The
/// other inputs are plain borrows, so that one method's output can feed the
/// next. Their memory stays allocated until the wait whatever happens to the
/// borrow, but a tensor that a memory manager holds and that is passed there
/// **must not be evicted before the wait**: the manager would count its memory
/// as free while the queue still holds it. And an output must not be
/// registered with a manager before [`Queue::wait`]: until then the manager's
/// copy of it to the host fails (see [`one_wait`]).
pub struct Queue<'env> {
    /// Keeps every argument of every launch alive and closed to other streams
    /// until it is dropped, and dropping it waits for the stream.
    ctx: ExecutionContext,
    mode: Mode,
    /// Invariant in `'env`, so that the borrow of a weight cannot be shortened
    /// inside the body.
    env: PhantomData<&'env mut &'env ()>,
}

impl<'env> Queue<'env> {
    fn new() -> Result<Self, KernelError> {
        let stream = with_default_device_policy(|policy| policy.next_stream())??;
        Ok(Queue {
            ctx: ExecutionContext::new(stream),
            mode: testing::mode(),
            env: PhantomData,
        })
    }

    /// Waits for everything submitted so far, after which its outputs can be
    /// read on any stream. The queue can be used further.
    pub fn wait(&mut self) -> Result<(), KernelError> {
        let stream = self.ctx.get_cuda_stream().clone();
        // Synchronizes the stream; nothing is submitted by it.
        value(()).sync_on(&stream)?;
        testing::count_wait();
        // Dropping the finished context releases what it holds.
        self.ctx = ExecutionContext::new(stream);
        Ok(())
    }

    /// Submits `op` to the queue's stream without waiting for it.
    pub(crate) fn run<O: DeviceOp>(
        &mut self,
        op: O,
    ) -> Result<<O as DeviceOp>::Output, KernelError> {
        // SAFETY: `execute` asks that the context is kept until the work has
        // completed, and that the host does not read the output before that.
        // `self` owns the context until it has waited (`wait`, or the drop of
        // the context, which waits or leaks). Every argument of a launch is
        // registered with the context by cutile, which keeps its memory
        // allocated and refuses a conflicting access made through cutile from
        // another stream, and `one_wait` returns a result only after a
        // successful wait. Inside the body the caller holds outputs earlier:
        // the same refusal covers them, and a raw copy from a tensor's pointer
        // by other code is that code's responsibility.
        let out = unsafe { op.execute(&self.ctx) }?;
        if self.mode == Mode::ZeroedAndWaited {
            self.wait()?;
        }
        Ok(out)
    }

    /// A new tensor of `shape` for a kernel launched next on this queue to
    /// write **every element** of. Its contents are undefined until then, so
    /// it must not reach a caller if the launch fails.
    pub(crate) fn output<T: DType>(&mut self, shape: &[usize]) -> Result<Tensor<T>, KernelError> {
        let len = shape
            .iter()
            .try_fold(1usize, |len, &d| len.checked_mul(d))
            .filter(|&len| len > 0 && i32::try_from(len).is_ok())
            .ok_or_else(|| {
                KernelError::shape(format!(
                    "an output of shape {shape:?} is empty or has too many elements"
                ))
            })?;
        if let Some(fill) = testing::fill(self.mode) {
            return self.run(api::full::<T>(fill, shape));
        }
        let out = self.run(Tensor::<T>::uninitialized(len))?;
        // SAFETY: nothing reads the tensor before the kernel that writes it:
        // every caller launches a kernel that stores all of it next, on this
        // stream, and drops it unread if that launch fails. A caller of the
        // queue gets it only after that launch, and cutile refuses another
        // stream's access until the wait; a raw copy from its pointer is the
        // caller's responsibility.
        let out = unsafe { out.assume_init() };
        Ok(out.reshape(shape)?)
    }
}

/// [`Queue::output`] for a wrapper that launches on a stream of its own.
pub(crate) fn allocate<T: DType>(shape: &[usize]) -> Result<Tensor<T>, KernelError> {
    one_wait(|queue| queue.output(shape))
}
