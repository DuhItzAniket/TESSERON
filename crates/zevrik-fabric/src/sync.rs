//! Unified atomic & interior-mutability primitives switching transparently between
//! zero-overhead `core::sync::atomic` (production / Miri) and `loom::sync::atomic`
//! (exhaustive C++11/ARMv8 weak-memory permutation model checking).

#[cfg(not(target_has_atomic = "64"))]
compile_error!(
    "zevrik-fabric requires hardware lock-free 64-bit atomics (target_has_atomic = \"64\") for cross-process /dev/shm seqlocks"
);

#[cfg(loom)]
pub(crate) use loom::cell::UnsafeCell;
#[cfg(loom)]
pub(crate) use loom::sync::atomic::{fence, AtomicU32, AtomicU64, AtomicUsize, Ordering};

#[cfg(not(loom))]
pub(crate) use core::sync::atomic::{fence, AtomicU32, AtomicU64, AtomicUsize, Ordering};

#[inline]
pub(crate) fn spin_loop_hint() {
    #[cfg(loom)]
    {
        loom::thread::yield_now();
    }
    #[cfg(not(loom))]
    {
        core::hint::spin_loop();
    }
}
