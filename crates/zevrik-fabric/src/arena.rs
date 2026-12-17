//! Lock-free zero-copy slab arena and temporal-safe capability handles (`ZevrikSlotHandle`).
//!
//! Resolves two cross-layer memory mismatches across TESSERON's engines:
//! 1. Replaces `GlintSDF`'s fixed 256-byte `RadioFrame.comm_payload` inline array so wait-free
//!    `rtrb` comm rings carry `16 B` `ZevrikSlotHandle` descriptors referencing `32–64 KiB`
//!    `Oktara` semantic tensors or `734 KiB` wideband 100 MHz I/Q grids zero-copy.
//! 2. Enables `Apsidal`'s `256 KiB` Wasm dApps to inspect metadata and route/dispatch `Kymara`
//!    GPU/pinned slots by capability handle without copying wideband payloads into Wasm memory,
//!    while generation counters prevent stale-handle Use-After-Free (UAF).

use core::cell::UnsafeCell as RawUnsafeCell;
use std::ops::Deref;

#[cfg(loom)]
use crate::sync::UnsafeCell as LoomAccessWitness;
use crate::sync::{spin_loop_hint, AtomicU32, AtomicUsize, Ordering};

/// Payload discriminant stored inside [`ZevrikSlotHandle::payload_kind`].
#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PayloadKind {
    /// Raw or FP16 OFDM PUSCH / SRS resource-grid I/Q samples (`Kymara` / `Kovara`).
    OfdmIqGrid = 1,
    /// Demapped soft LLR vector (`Kymara` -> LDPC / `Zevrik`).
    SoftLlrBlock = 2,
    /// Multi-tap complex Channel Impulse Response sensing echo (`Kovara`).
    IsacCirEcho = 3,
    /// Unpruned or pruned NCHW split-AI semantic feature tensor (`Oktara`).
    SemanticTensor = 4,
    /// Generic 5G/6G user-plane transport block / MAC PDU.
    TransportBlockPdu = 5,
}

impl PayloadKind {
    /// Converts raw `u16` wire discriminant back into `Option<PayloadKind>`.
    #[inline]
    pub const fn from_u16(raw: u16) -> Option<Self> {
        match raw {
            1 => Some(Self::OfdmIqGrid),
            2 => Some(Self::SoftLlrBlock),
            3 => Some(Self::IsacCirEcho),
            4 => Some(Self::SemanticTensor),
            5 => Some(Self::TransportBlockPdu),
            _ => None,
        }
    }
}

/// Compact 16-byte capability handle passed zero-copy across ring buffers and Wasm hostcalls.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct ZevrikSlotHandle {
    /// Index into [`ZevrikArena`] (`0..num_slots`).
    pub slot_idx: u32,
    /// Monotonic odd/even generation tag preventing stale handle reuse (temporal safety).
    pub generation: u32,
    /// Populated byte length inside the slab (`<= slab_capacity`).
    pub len_bytes: u32,
    /// Discriminant from [`PayloadKind`] (`u16`).
    pub payload_kind: u16,
    /// Application/engine bitflags (e.g., `FP16`, `PINNED_DMA`, `PRUNED`).
    pub flags: u16,
}

const _: () = assert!(core::mem::size_of::<ZevrikSlotHandle>() == 16);

impl ZevrikSlotHandle {
    /// Packs the 16-byte handle into two `u64` registers for zero-overhead Wasm hostcall passing.
    #[inline]
    pub const fn to_wasm_regs(self) -> (u64, u64) {
        let lo = (self.slot_idx as u64) | ((self.generation as u64) << 32);
        let hi = (self.len_bytes as u64)
            | ((self.payload_kind as u64) << 32)
            | ((self.flags as u64) << 48);
        (lo, hi)
    }

    /// Reconstructs [`ZevrikSlotHandle`] from two `u64` Wasm hostcall arguments.
    #[inline]
    pub const fn from_wasm_regs(lo: u64, hi: u64) -> Self {
        Self {
            slot_idx: (lo & 0xFFFF_FFFF) as u32,
            generation: (lo >> 32) as u32,
            len_bytes: (hi & 0xFFFF_FFFF) as u32,
            payload_kind: ((hi >> 32) & 0xFFFF) as u16,
            flags: ((hi >> 48) & 0xFFFF) as u16,
        }
    }
}

/// Errors returned by [`ZevrikArena`] capability validation and lifecycle transitions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArenaError {
    /// `num_slots` must be a non-zero power of two and `slab_capacity > 0`.
    InvalidConfiguration,
    /// Handle `slot_idx` exceeds arena capacity.
    SlotOutOfRange,
    /// Handle `generation` or lifecycle state does not match (stale or double-freed capability).
    StaleOrInvalidHandle,
    /// Frozen byte length exceeds the slab's pre-allocated capacity.
    LengthExceedsCapacity,
    /// Attempted to release a frozen slab while one or more [`ArenaReadGuard`]s remain active.
    ReadersStillActive,
}

#[repr(C, align(64))]
struct CachePaddedAtomicUsize(AtomicUsize);

struct MpmcSlot {
    sequence: AtomicUsize,
    value: AtomicU32,
}

/// Safe, lock-free Vyukov bounded MPMC ring queue of `u32` slab indices (`0` steady-state allocs).
struct LockFreeIndexQueue {
    cells: Box<[MpmcSlot]>,
    mask: usize,
    enqueue_pos: CachePaddedAtomicUsize,
    dequeue_pos: CachePaddedAtomicUsize,
}

impl LockFreeIndexQueue {
    fn new_prefilled(capacity: usize) -> Self {
        debug_assert!(capacity.is_power_of_two());
        let mut cells = Vec::with_capacity(capacity);
        for i in 0..capacity {
            // Pre-filled full queue: cell `i` holds index `i` with sequence `i + 1` ready for dequeue.
            cells.push(MpmcSlot {
                sequence: AtomicUsize::new(i + 1),
                value: AtomicU32::new(i as u32),
            });
        }
        Self {
            cells: cells.into_boxed_slice(),
            mask: capacity - 1,
            enqueue_pos: CachePaddedAtomicUsize(AtomicUsize::new(capacity)),
            dequeue_pos: CachePaddedAtomicUsize(AtomicUsize::new(0)),
        }
    }

    #[inline]
    fn try_pop(&self) -> Option<u32> {
        let mut pos = self.dequeue_pos.0.load(Ordering::Relaxed);
        loop {
            let cell = &self.cells[pos & self.mask];
            let seq = cell.sequence.load(Ordering::Acquire);
            let diff = (seq as isize) - (pos.wrapping_add(1) as isize);
            if diff == 0 {
                match self.dequeue_pos.0.compare_exchange_weak(
                    pos,
                    pos.wrapping_add(1),
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => {
                        let val = cell.value.load(Ordering::Relaxed);
                        cell.sequence.store(
                            pos.wrapping_add(self.mask).wrapping_add(1),
                            Ordering::Release,
                        );
                        return Some(val);
                    }
                    Err(actual) => pos = actual,
                }
            } else if diff < 0 {
                return None;
            } else {
                pos = self.dequeue_pos.0.load(Ordering::Relaxed);
            }
            spin_loop_hint();
        }
    }

    #[inline]
    fn push_guaranteed(&self, idx: u32) {
        let mut pos = self.enqueue_pos.0.load(Ordering::Relaxed);
        loop {
            let cell = &self.cells[pos & self.mask];
            let seq = cell.sequence.load(Ordering::Acquire);
            let diff = (seq as isize) - (pos as isize);
            if diff == 0 {
                match self.enqueue_pos.0.compare_exchange_weak(
                    pos,
                    pos.wrapping_add(1),
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => {
                        cell.value.store(idx, Ordering::Relaxed);
                        cell.sequence.store(pos.wrapping_add(1), Ordering::Release);
                        return;
                    }
                    Err(actual) => pos = actual,
                }
            } else {
                pos = self.enqueue_pos.0.load(Ordering::Relaxed);
            }
            spin_loop_hint();
        }
    }
}

const SLOT_STATE_FREE: u32 = 0;
const SLOT_STATE_WRITING: u32 = 1;
const SLOT_STATE_FROZEN: u32 = 2;

#[repr(C, align(64))]
struct AlignedBlock([u8; 64]);

struct SlabEntry {
    state: AtomicU32,
    generation: AtomicU32,
    active_readers: AtomicU32,
    frozen_len: AtomicU32,
    /// Pre-allocated 64-byte cache-line-aligned backing memory with interior mutability inside
    /// the slice elements (`Box<[UnsafeCell<AlignedBlock>]>`), guaranteeing `SharedReadWrite`
    /// provenance under both Stacked Borrows and Tree Borrows (`cargo +nightly miri test`).
    storage: Box<[RawUnsafeCell<AlignedBlock>]>,
    #[cfg(loom)]
    loom_witness: LoomAccessWitness<u64>,
    byte_cap: usize,
}

impl SlabEntry {
    fn new(slab_capacity: usize) -> Self {
        let blocks = slab_capacity.div_ceil(64);
        let mut vec = Vec::with_capacity(blocks);
        for _ in 0..blocks {
            vec.push(RawUnsafeCell::new(AlignedBlock([0u8; 64])));
        }
        Self {
            state: AtomicU32::new(SLOT_STATE_FREE),
            generation: AtomicU32::new(1),
            active_readers: AtomicU32::new(0),
            frozen_len: AtomicU32::new(0),
            storage: vec.into_boxed_slice(),
            #[cfg(loom)]
            loom_witness: LoomAccessWitness::new(0),
            byte_cap: slab_capacity,
        }
    }
}

/// Pre-allocated lock-free zero-copy slab arena shared across TESSERON real-time threads.
pub struct ZevrikArena {
    slabs: Box<[SlabEntry]>,
    free_ring: LockFreeIndexQueue,
    available: AtomicUsize,
    slab_capacity: usize,
}

// SAFETY: Exclusive mutable slab access is gated by atomic transition `FREE -> WRITING` (owned by
// a single `!Clone` `ArenaWriteLease`), and shared immutable access is gated by `WRITING -> FROZEN`
// + `active_readers` reference counting before `FROZEN -> FREE` recycling.
unsafe impl Send for ZevrikArena {}
// SAFETY: See `Send` invariant above; all lifecycle metadata uses `Acquire`/`Release` atomics.
unsafe impl Sync for ZevrikArena {}

impl core::fmt::Debug for ZevrikArena {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ZevrikArena")
            .field("num_slots", &self.capacity())
            .field("slab_capacity", &self.slab_capacity)
            .field("available", &self.available())
            .finish()
    }
}

impl ZevrikArena {
    /// Pre-allocates `num_slots` (power of two) 64B-aligned slabs of `slab_capacity` bytes each.
    pub fn new(num_slots: usize, slab_capacity: usize) -> Result<Self, ArenaError> {
        if num_slots == 0 || !num_slots.is_power_of_two() || slab_capacity == 0 {
            return Err(ArenaError::InvalidConfiguration);
        }
        let mut slabs = Vec::with_capacity(num_slots);
        for _ in 0..num_slots {
            slabs.push(SlabEntry::new(slab_capacity));
        }
        Ok(Self {
            slabs: slabs.into_boxed_slice(),
            free_ring: LockFreeIndexQueue::new_prefilled(num_slots),
            available: AtomicUsize::new(num_slots),
            slab_capacity,
        })
    }

    /// Total number of slabs in the arena.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.slabs.len()
    }

    /// Maximum byte capacity of each individual slab.
    #[inline]
    pub const fn slab_capacity(&self) -> usize {
        self.slab_capacity
    }

    /// Approximate count of currently free slabs.
    #[inline]
    pub fn available(&self) -> usize {
        self.available.load(Ordering::Relaxed)
    }

    /// Non-blocking zero-allocation slab acquisition returning an affine [`ArenaWriteLease`].
    #[inline]
    pub fn try_acquire(&self) -> Option<ArenaWriteLease<'_>> {
        let slot_idx = self.free_ring.try_pop()?;
        self.available.fetch_sub(1, Ordering::Relaxed);
        let entry = &self.slabs[slot_idx as usize];
        let prev = entry.state.swap(SLOT_STATE_WRITING, Ordering::AcqRel);
        debug_assert_eq!(prev, SLOT_STATE_FREE, "popped free-ring slab must be FREE");
        let gen = entry.generation.load(Ordering::Acquire);
        Some(ArenaWriteLease {
            arena: self,
            slot_idx,
            generation: gen,
            committed: false,
        })
    }

    /// Borrows a zero-copy read guard `&[u8]` from a frozen [`ZevrikSlotHandle`].
    ///
    /// Rejects stale generations or slabs not in `FROZEN` state with [`ArenaError::StaleOrInvalidHandle`].
    #[inline]
    pub fn read_frozen(&self, handle: ZevrikSlotHandle) -> Result<ArenaReadGuard<'_>, ArenaError> {
        let idx = handle.slot_idx as usize;
        if idx >= self.slabs.len() {
            return Err(ArenaError::SlotOutOfRange);
        }
        let entry = &self.slabs[idx];

        // Optimistically increment `active_readers`, then verify `state == FROZEN` and `generation`.
        entry.active_readers.fetch_add(1, Ordering::AcqRel);
        let state = entry.state.load(Ordering::Acquire);
        let gen = entry.generation.load(Ordering::Acquire);
        let frozen_len = entry.frozen_len.load(Ordering::Acquire);

        if state != SLOT_STATE_FROZEN || gen != handle.generation || handle.len_bytes > frozen_len {
            entry.active_readers.fetch_sub(1, Ordering::AcqRel);
            return Err(ArenaError::StaleOrInvalidHandle);
        }

        Ok(ArenaReadGuard {
            entry,
            len: handle.len_bytes as usize,
        })
    }

    /// Releases a frozen [`ZevrikSlotHandle`] back into the lock-free arena (`0` heap allocations).
    ///
    /// Increments the slot's generation counter so any lingering copies of `handle` fail validation.
    #[inline]
    pub fn release(&self, handle: ZevrikSlotHandle) -> Result<(), ArenaError> {
        let idx = handle.slot_idx as usize;
        if idx >= self.slabs.len() {
            return Err(ArenaError::SlotOutOfRange);
        }
        let entry = &self.slabs[idx];

        if entry.generation.load(Ordering::Acquire) != handle.generation {
            return Err(ArenaError::StaleOrInvalidHandle);
        }
        if entry.active_readers.load(Ordering::Acquire) != 0 {
            return Err(ArenaError::ReadersStillActive);
        }

        // Atomically transition `FROZEN -> WRITING` (quiescent teardown state) so no new readers attach.
        if entry
            .state
            .compare_exchange(
                SLOT_STATE_FROZEN,
                SLOT_STATE_WRITING,
                Ordering::AcqRel,
                Ordering::Relaxed,
            )
            .is_err()
        {
            return Err(ArenaError::StaleOrInvalidHandle);
        }

        // Re-check `active_readers` after blocking new attaches.
        if entry.active_readers.load(Ordering::Acquire) != 0 {
            entry.state.store(SLOT_STATE_FROZEN, Ordering::Release);
            return Err(ArenaError::ReadersStillActive);
        }

        // Bump generation (wrapping non-zero) to invalidate all copies of `handle`.
        let next_gen = entry
            .generation
            .load(Ordering::Relaxed)
            .wrapping_add(1)
            .max(1);
        entry.generation.store(next_gen, Ordering::Release);
        entry.frozen_len.store(0, Ordering::Relaxed);
        entry.state.store(SLOT_STATE_FREE, Ordering::Release);

        self.free_ring.push_guaranteed(handle.slot_idx);
        self.available.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}

/// Affine exclusive write lease over a pre-allocated slab (`!Copy`, `!Clone`).
///
/// If dropped without calling [`Self::freeze`], automatically recycles the slab back to the arena.
#[must_use = "populate slab and call .freeze(...) to obtain a ZevrikSlotHandle"]
pub struct ArenaWriteLease<'arena> {
    arena: &'arena ZevrikArena,
    slot_idx: u32,
    generation: u32,
    committed: bool,
}

impl<'arena> ArenaWriteLease<'arena> {
    /// Mutable zero-copy byte slice covering the entire pre-allocated slab (`slab_capacity` bytes).
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        let entry = &self.arena.slabs[self.slot_idx as usize];
        #[cfg(loom)]
        entry.loom_witness.with_mut(|p| {
            // SAFETY: Loom causal write tracking verifies zero concurrent reader/writer overlap.
            unsafe { *p = (*p).wrapping_add(1) };
        });
        // SAFETY: `ArenaWriteLease` owns the unique `SLOT_STATE_WRITING` transition for `slot_idx`;
        // `entry.storage` is `Box<[UnsafeCell<AlignedBlock>]>`, so `as_ptr()` carries `SharedReadWrite`
        // provenance over the entire `blocks * 64 >= byte_cap` allocation (Stacked & Tree Borrows clean).
        unsafe {
            let raw_ptr = RawUnsafeCell::raw_get(entry.storage.as_ptr()).cast::<u8>();
            core::slice::from_raw_parts_mut(raw_ptr, entry.byte_cap)
        }
    }

    /// Consumes the exclusive write lease and transitions the slab to immutable `FROZEN` state,
    /// returning a lightweight 16-byte [`ZevrikSlotHandle`].
    #[inline]
    pub fn freeze(
        mut self,
        written_len: usize,
        kind: PayloadKind,
        flags: u16,
    ) -> Result<ZevrikSlotHandle, ArenaError> {
        let entry = &self.arena.slabs[self.slot_idx as usize];
        if written_len > entry.byte_cap || written_len > (u32::MAX as usize) {
            return Err(ArenaError::LengthExceedsCapacity);
        }
        let len_u32 = written_len as u32;
        entry.frozen_len.store(len_u32, Ordering::Relaxed);
        // `Release` store publishes all written slab bytes before `SLOT_STATE_FROZEN` becomes visible.
        entry.state.store(SLOT_STATE_FROZEN, Ordering::Release);
        self.committed = true;

        Ok(ZevrikSlotHandle {
            slot_idx: self.slot_idx,
            generation: self.generation,
            len_bytes: len_u32,
            payload_kind: kind as u16,
            flags,
        })
    }
}

impl Drop for ArenaWriteLease<'_> {
    fn drop(&mut self) {
        if !self.committed {
            let entry = &self.arena.slabs[self.slot_idx as usize];
            let next_gen = entry
                .generation
                .load(Ordering::Relaxed)
                .wrapping_add(1)
                .max(1);
            entry.generation.store(next_gen, Ordering::Release);
            entry.frozen_len.store(0, Ordering::Relaxed);
            entry.state.store(SLOT_STATE_FREE, Ordering::Release);
            self.arena.free_ring.push_guaranteed(self.slot_idx);
            self.arena.available.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// RAII zero-copy read guard keeping a frozen slab pinned until dropped.
pub struct ArenaReadGuard<'arena> {
    entry: &'arena SlabEntry,
    len: usize,
}

impl Deref for ArenaReadGuard<'_> {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &[u8] {
        #[cfg(loom)]
        self.entry.loom_witness.with(|p| {
            // SAFETY: Loom causal read tracking verifies no concurrent writer touches `entry`.
            let _ = unsafe { *p };
        });
        // SAFETY: `entry.state` was verified `SLOT_STATE_FROZEN` after incrementing `active_readers`,
        // preventing `release()` from recycling or mutating `entry.storage` while this guard lives.
        unsafe {
            let raw_ptr = (RawUnsafeCell::raw_get(self.entry.storage.as_ptr())
                as *const AlignedBlock)
                .cast::<u8>();
            core::slice::from_raw_parts(raw_ptr, self.len)
        }
    }
}

impl Drop for ArenaReadGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.entry.active_readers.fetch_sub(1, Ordering::AcqRel);
    }
}
