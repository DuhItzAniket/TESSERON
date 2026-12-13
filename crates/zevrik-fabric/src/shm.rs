//! Minimal POSIX file-backed `mmap` shared-memory region for zero-GIL / cross-process IPC.
//!
//! Only used when mapping `ZevrikStateTable` or `zevrik-e3` buffers across OS processes
//! (e.g., Rust real-time daemon <-> Python Sionna 2.2 / `e3agent-standalone`).

#![cfg(unix)]

use std::fs::{File, OpenOptions};
use std::io;
use std::os::fd::AsRawFd;
use std::path::Path;
use std::ptr::NonNull;

const PROT_READ: i32 = 0x1;
const PROT_WRITE: i32 = 0x2;
const MAP_SHARED: i32 = 0x01;

// Linux / POSIX `MAP_FAILED` is `(void *) -1`.
const MAP_FAILED_ADDR: usize = usize::MAX;

extern "C" {
    fn mmap(
        addr: *mut core::ffi::c_void,
        length: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut core::ffi::c_void;

    fn munmap(addr: *mut core::ffi::c_void, length: usize) -> i32;
}

/// RAII shared-memory region backed by a POSIX `MAP_SHARED` memory-mapped file.
///
/// All bytes exposed through `ShmRegion` must be accessed exclusively via atomic instructions
/// (`AtomicU64` / `AtomicU32` / `AtomicU8`) when shared concurrently across processes so
/// Rust's aliasing and data-race model is strictly respected.
#[derive(Debug)]
pub struct ShmRegion {
    ptr: NonNull<u8>,
    len: usize,
    _file: File,
}

// SAFETY: `MAP_SHARED` kernel pages addressed via atomic operations are safe to move and share
// across OS threads; `Drop` unmaps the region once the final owner drops `ShmRegion`.
unsafe impl Send for ShmRegion {}
// SAFETY: Callers access shared regions strictly through atomic types (`ZevrikAtomicSlot`, etc.).
unsafe impl Sync for ShmRegion {}

impl ShmRegion {
    /// Creates (or truncates/extends) a backing file of `len` bytes aligned by the OS page table
    /// and maps it `PROT_READ | PROT_WRITE`, `MAP_SHARED`.
    pub fn open_or_create(
        path: impl AsRef<Path>,
        len: usize,
        truncate_zero: bool,
    ) -> io::Result<Self> {
        if len == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "ShmRegion length must be non-zero",
            ));
        }

        let mut opts = OpenOptions::new();
        opts.read(true).write(true).create(true);
        if truncate_zero {
            opts.truncate(true);
        }
        let file = opts.open(path.as_ref())?;
        let current_len = file.metadata()?.len();
        if truncate_zero || current_len < len as u64 {
            file.set_len(len as u64)?;
        }

        // SAFETY: `file.as_raw_fd()` is a valid open file descriptor sized to at least `len` bytes;
        // kernel returns either `MAP_FAILED` (`-1isize`) or a page-aligned (`>= 4096`, hence 64B-aligned) pointer.
        let raw = unsafe {
            mmap(
                core::ptr::null_mut(),
                len,
                PROT_READ | PROT_WRITE,
                MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };

        if (raw as usize) == MAP_FAILED_ADDR || raw.is_null() {
            return Err(io::Error::last_os_error());
        }

        debug_assert_eq!(
            (raw as usize) % 64,
            0,
            "OS page-aligned mmap must satisfy 64-byte cache-line alignment"
        );

        // SAFETY: Checked `raw` is neither null nor `MAP_FAILED`.
        let ptr = unsafe { NonNull::new_unchecked(raw.cast::<u8>()) };

        Ok(Self {
            ptr,
            len,
            _file: file,
        })
    }

    /// Raw base pointer (guaranteed page-aligned, hence 64-byte cache-line aligned).
    #[inline]
    pub const fn as_ptr(&self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    /// Mapped byte length.
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Always `false` because zero-length mappings are rejected at construction.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Drop for ShmRegion {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` and `self.len` come directly from a successful `mmap` call in `open_or_create`.
        let _ = unsafe { munmap(self.ptr.as_ptr().cast::<core::ffi::c_void>(), self.len) };
    }
}
