//! Switches for the tests that compare the queue's results bit for bit. They
//! change what a new output holds and when a queue waits, never a result and
//! never what is safe. Not part of the API.

use std::any::Any;
use std::cell::Cell;
use std::marker::PhantomData;

use cutile::half::{bf16, f16};
use cutile::prelude::DType;

/// What the queues of this thread do.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Mode {
    /// Outputs are uninitialized and a queue waits when asked to.
    Production,
    /// Outputs are filled with zeros and a queue waits after every step.
    ZeroedAndWaited,
    /// Outputs are filled with NaN.
    NanMarked,
}

thread_local! {
    static MODE: Cell<Mode> = const { Cell::new(Mode::Production) };
    static FILLS: Cell<usize> = const { Cell::new(0) };
    static WAITS: Cell<usize> = const { Cell::new(0) };
}

/// Puts the thread's previous mode back when dropped, also on a panic.
#[must_use = "the mode ends when the guard is dropped"]
pub struct Guard {
    previous: Mode,
    /// The mode is the thread's, so the guard stays on it.
    not_send: PhantomData<*const ()>,
}

impl Drop for Guard {
    fn drop(&mut self) {
        MODE.set(self.previous);
    }
}

fn set(mode: Mode) -> Guard {
    Guard {
        previous: MODE.replace(mode),
        not_send: PhantomData,
    }
}

/// Until the guard drops, every new output is filled with zeros and a queue
/// waits after every step: the fills and waits the wrappers made before
/// queues, in the present code.
pub fn zeroed_and_waited() -> Guard {
    set(Mode::ZeroedAndWaited)
}

/// Until the guard drops, every new output is filled with NaN (1 for a type
/// that has none), so that an element no kernel wrote shows in the result.
pub fn nan_marked() -> Guard {
    set(Mode::NanMarked)
}

/// The outputs this thread's queues have filled so far.
pub fn filled_outputs() -> usize {
    FILLS.get()
}

/// The waits this thread's queues have made so far.
pub fn queue_waits() -> usize {
    WAITS.get()
}

pub(crate) fn mode() -> Mode {
    MODE.get()
}

pub(crate) fn count_wait() {
    WAITS.set(WAITS.get() + 1);
}

/// What a new output of a queue in `mode` is filled with, if anything.
pub(crate) fn fill<T: DType>(mode: Mode) -> Option<T> {
    let value = match mode {
        Mode::Production => return None,
        Mode::ZeroedAndWaited => T::zero(),
        Mode::NanMarked => nan::<T>().unwrap_or_else(T::one),
    };
    FILLS.set(FILLS.get() + 1);
    Some(value)
}

/// A NaN of `T`, if `T` is a float type.
fn nan<T: DType>() -> Option<T> {
    fn when_it_is<V: Any, T: Any + Copy>(v: V) -> Option<T> {
        (&v as &dyn Any).downcast_ref::<T>().copied()
    }
    when_it_is(f32::NAN)
        .or_else(|| when_it_is(f64::NAN))
        .or_else(|| when_it_is(bf16::NAN))
        .or_else(|| when_it_is(f16::NAN))
}
