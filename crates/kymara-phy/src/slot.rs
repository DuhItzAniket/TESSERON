//! Affine typestate DMA buffer automaton (`PinnedSlot` -> `InFlightSlot` -> `CompletedSlot`),
//! lock-free slot index ring, and pre-DMA zero-copy ISAC sensing tap into `ZevrikArena`.

#![forbid(unsafe_code)]

use core::marker::PhantomData;
use core::sync::atomic::{AtomicUsize, Ordering};

use zevrik_fabric::{ArenaError, PayloadKind, ZevrikArena, ZevrikSlotHandle};

use crate::engine_bank::CapturedSlotGraph;
use crate::ffi::{CudaError, RawSlotBuffers, RawStream};
use crate::grid::{OfdmGridShape, SampleDtype, F16};

/// Non-blocking CUDA stream wrapper (`cudaStreamNonBlocking`).
pub struct CudaStream {
    pub(crate) raw: RawStream,
}

impl CudaStream {
    /// Creates a new non-blocking CUDA stream.
    pub fn new() -> Result<Self, CudaError> {
        Ok(Self {
            raw: RawStream::new()?,
        })
    }

    /// Blocks the calling host thread until all queued work on this stream completes.
    pub fn synchronize(&self) -> Result<(), CudaError> {
        self.raw.synchronize()
    }

    /// Opaque runtime stream handle address for diagnostics / Nsight tracing.
    #[inline]
    pub fn raw_handle_addr(&self) -> usize {
        self.raw.raw_addr()
    }
}

#[repr(C, align(64))]
struct CachePaddedCursor(AtomicUsize);

#[repr(C, align(64))]
struct MpmcCell {
    sequence: AtomicUsize,
    value: AtomicUsize,
}

/// 100% safe, 64-byte cache-line-aligned Vyukov bounded lock-free MPMC slot index ring (`0` allocs,
/// sound under multi-producer `KymaraSlotPool: Sync` access and verified under Miri Tree Borrows).
struct LockFreeIndexRing {
    cells: Box<[MpmcCell]>,
    mask: usize,
    enqueue_pos: CachePaddedCursor,
    dequeue_pos: CachePaddedCursor,
}

impl LockFreeIndexRing {
    fn new_prefilled(capacity: usize) -> Self {
        let ring_cap = capacity.next_power_of_two().max(2);
        let mut cells = Vec::with_capacity(ring_cap);
        for i in 0..ring_cap {
            if i < capacity {
                cells.push(MpmcCell {
                    sequence: AtomicUsize::new(i + 1),
                    value: AtomicUsize::new(i),
                });
            } else {
                cells.push(MpmcCell {
                    sequence: AtomicUsize::new(i),
                    value: AtomicUsize::new(0),
                });
            }
        }
        Self {
            cells: cells.into_boxed_slice(),
            mask: ring_cap - 1,
            enqueue_pos: CachePaddedCursor(AtomicUsize::new(capacity)),
            dequeue_pos: CachePaddedCursor(AtomicUsize::new(0)),
        }
    }

    #[inline]
    fn try_pop(&self) -> Option<usize> {
        let mut pos = self.dequeue_pos.0.load(Ordering::Relaxed);
        loop {
            let cell = &self.cells[pos & self.mask];
            let seq = cell.sequence.load(Ordering::Acquire);
            let diff = (seq as isize).wrapping_sub((pos.wrapping_add(1)) as isize);
            if diff == 0 {
                match self.dequeue_pos.0.compare_exchange_weak(
                    pos,
                    pos.wrapping_add(1),
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => {
                        let val = cell.value.load(Ordering::Relaxed);
                        cell.sequence
                            .store(pos.wrapping_add(self.mask + 1), Ordering::Release);
                        return Some(val);
                    }
                    Err(next_pos) => pos = next_pos,
                }
            } else if diff < 0 {
                return None;
            } else {
                pos = self.dequeue_pos.0.load(Ordering::Relaxed);
            }
        }
    }

    #[inline]
    fn push(&self, idx: usize) {
        let mut pos = self.enqueue_pos.0.load(Ordering::Relaxed);
        loop {
            let cell = &self.cells[pos & self.mask];
            let seq = cell.sequence.load(Ordering::Acquire);
            let diff = (seq as isize).wrapping_sub(pos as isize);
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
                    Err(next_pos) => pos = next_pos,
                }
            } else if diff < 0 {
                // Transient window: a concurrent consumer has claimed `(pos - ring_cap)` via CAS on
                // `dequeue_pos` and is about to publish `cell.sequence = pos` with `Release`.
                // Because `KymaraSlotPool` has a fixed `capacity <= ring_cap` and `push` is only
                // invoked when returning an acquired slot, true overflow is impossible; wait for
                // the consumer's release store to become visible.
                #[cfg(miri)]
                std::thread::yield_now();
                #[cfg(not(miri))]
                core::hint::spin_loop();
                pos = self.enqueue_pos.0.load(Ordering::Relaxed);
            } else {
                pos = self.enqueue_pos.0.load(Ordering::Relaxed);
            }
        }
    }

    #[inline]
    fn available(&self) -> usize {
        let deq = self.dequeue_pos.0.load(Ordering::Acquire);
        let enq = self.enqueue_pos.0.load(Ordering::Acquire);
        enq.saturating_sub(deq)
    }
}

/// Pre-allocated pool of page-locked host + GPU device OFDM resource-grid & LLR slots.
pub struct KymaraSlotPool {
    pub(crate) buffers: Box<[RawSlotBuffers]>,
    ring: LockFreeIndexRing,
    shape: OfdmGridShape,
    dtype: SampleDtype,
}

impl KymaraSlotPool {
    /// Allocates `num_slots` FP32 page-locked host + GPU device slots once at startup.
    pub fn new(shape: OfdmGridShape, num_slots: usize) -> Result<Self, CudaError> {
        Self::new_with_dtype(shape, SampleDtype::F32, num_slots)
    }

    /// Allocates `num_slots` slots with explicit [`SampleDtype`] (`F32` or half-bandwidth `F16`).
    pub fn new_with_dtype(
        shape: OfdmGridShape,
        dtype: SampleDtype,
        num_slots: usize,
    ) -> Result<Self, CudaError> {
        if num_slots == 0 {
            return Err(CudaError {
                code: -1,
                context: "KymaraSlotPool num_slots must be > 0",
            });
        }
        let mut buffers = Vec::with_capacity(num_slots);
        for _ in 0..num_slots {
            buffers.push(RawSlotBuffers::new(shape, dtype)?);
        }
        Ok(Self {
            buffers: buffers.into_boxed_slice(),
            ring: LockFreeIndexRing::new_prefilled(num_slots),
            shape,
            dtype,
        })
    }

    /// Non-blocking acquisition of an idle [`PinnedSlot`] (`None` if all slots are in flight).
    #[inline]
    pub fn try_acquire(&self) -> Option<PinnedSlot<'_>> {
        let slot_id = self.ring.try_pop()?;
        self.buffers[slot_id].acquire_lease();
        Some(KymaraSlot {
            pool: self,
            slot_id,
            seq: 0,
            profile_id: 0,
            transferred: false,
            _state: PhantomData,
        })
    }

    /// Total pre-allocated slot capacity.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.buffers.len()
    }

    /// Number of currently idle slots available for immediate acquisition.
    #[inline]
    pub fn available(&self) -> usize {
        self.ring.available()
    }

    /// OFDM resource-grid geometry of this pool.
    #[inline]
    pub const fn shape(&self) -> OfdmGridShape {
        self.shape
    }

    /// Scalar element precision (`F32` or `F16`) of this pool.
    #[inline]
    pub const fn dtype(&self) -> SampleDtype {
        self.dtype
    }
}

mod private {
    pub trait Sealed {}
}

/// Sealed compile-time typestate marker governing allowed operations on a [`KymaraSlot`].
pub trait SlotState: private::Sealed {
    /// Whether dropping a slot in this state requires `cudaEventSynchronize` before recycling.
    const NEEDS_SYNC_ON_DROP: bool;
}

/// Host exclusively owns page-locked I/Q memory; GPU has zero active DMA on this slot.
pub enum HostPinned {}
/// Asynchronous H2D DMA / TensorRT kernel / CUDA Graph is in flight on GPU; **host access forbidden**.
pub enum DeviceInFlight {}
/// Completion `CudaEvent` has synchronized; host may read demapped LLRs zero-copy.
pub enum Completed {}

impl private::Sealed for HostPinned {}
impl private::Sealed for DeviceInFlight {}
impl private::Sealed for Completed {}

impl SlotState for HostPinned {
    const NEEDS_SYNC_ON_DROP: bool = false;
}
impl SlotState for DeviceInFlight {
    const NEEDS_SYNC_ON_DROP: bool = true;
}
impl SlotState for Completed {
    const NEEDS_SYNC_ON_DROP: bool = false;
}

/// Affine phantom-typed handle over one pre-allocated baseband slot (`!Copy`, `!Clone`).
#[must_use = "KymaraSlot owns an exclusive DMA lease; advance its typestate or let Drop recycle it"]
pub struct KymaraSlot<'pool, S: SlotState> {
    pub(crate) pool: &'pool KymaraSlotPool,
    pub(crate) slot_id: usize,
    pub(crate) seq: u64,
    pub(crate) profile_id: u8,
    pub(crate) transferred: bool,
    _state: PhantomData<S>,
}

/// Host-writable page-locked I/Q slot state.
pub type PinnedSlot<'pool> = KymaraSlot<'pool, HostPinned>;
/// GPU in-flight DMA/inference slot state (zero host slice methods exist on this type).
pub type InFlightSlot<'pool> = KymaraSlot<'pool, DeviceInFlight>;
/// Synchronized output slot state exposing demapped soft LLRs.
pub type CompletedSlot<'pool> = KymaraSlot<'pool, Completed>;

impl<'pool, S: SlotState> KymaraSlot<'pool, S> {
    /// Pool slot index (`0..pool.capacity()`).
    #[inline]
    pub const fn slot_index(&self) -> usize {
        self.slot_id
    }

    /// Monotonic TTI sequence number stamped on this slot.
    #[inline]
    pub const fn seq(&self) -> u64 {
        self.seq
    }

    /// Selected `Kymara` engine profile ID (`0=LoS, 1=NLoS, 2=HighDoppler`).
    #[inline]
    pub const fn profile_id(&self) -> u8 {
        self.profile_id
    }

    /// Grid shape of the underlying pool.
    #[inline]
    pub const fn shape(&self) -> OfdmGridShape {
        self.pool.shape()
    }

    /// Element precision (`F32` or `F16`) of the underlying pool.
    #[inline]
    pub const fn dtype(&self) -> SampleDtype {
        self.pool.dtype()
    }
}

impl<'pool> PinnedSlot<'pool> {
    /// Stamps the TTI slot sequence number.
    #[inline]
    pub fn set_seq(&mut self, seq: u64) {
        self.seq = seq;
    }

    /// Stamps the active neural receiver profile ID.
    #[inline]
    pub fn set_profile_id(&mut self, profile_id: u8) {
        self.profile_id = profile_id;
    }

    /// Read-only view of page-locked `f32` I/Q samples.
    #[inline]
    pub fn as_iq_slice(&self) -> &[f32] {
        self.pool.buffers[self.slot_id].iq_f32_slice()
    }

    /// Mutable view of page-locked `f32` I/Q samples (`HostPinned` state only).
    #[inline]
    pub fn as_iq_mut_slice(&mut self) -> &mut [f32] {
        self.pool.buffers[self.slot_id].iq_f32_mut_slice()
    }

    /// Read-only view of page-locked `F16` I/Q samples.
    #[inline]
    pub fn as_iq_f16_slice(&self) -> &[F16] {
        self.pool.buffers[self.slot_id].iq_f16_slice()
    }

    /// Mutable view of page-locked `F16` I/Q samples (`HostPinned` state only).
    #[inline]
    pub fn as_iq_f16_mut_slice(&mut self) -> &mut [F16] {
        self.pool.buffers[self.slot_id].iq_f16_mut_slice()
    }

    /// Pre-DMA ISAC tap: stages a read-only snapshot of the raw I/Q bytes into [`ZevrikArena`]
    /// for parallel `Kovara` 3D Range-Doppler processing *before* [`Self::submit_h2d`] consumes `self`.
    #[inline]
    pub fn tap_iq_into_zevrik(
        &self,
        arena: &ZevrikArena,
        cell_id: u16,
    ) -> Result<Option<ZevrikSlotHandle>, ArenaError> {
        let Some(mut lease) = arena.try_acquire() else {
            // Producer Rule: never stall Class-A L1 PHY if Class-C sensing arena is momentarily full.
            return Ok(None);
        };
        let raw_iq = self.pool.buffers[self.slot_id].raw_iq_bytes();
        let dst = lease.as_mut_slice();
        if raw_iq.len() > dst.len() {
            return Err(ArenaError::LengthExceedsCapacity);
        }
        dst[..raw_iq.len()].copy_from_slice(raw_iq);
        let handle = lease.freeze(raw_iq.len(), PayloadKind::IsacCirEcho, cell_id)?;
        Ok(Some(handle))
    }

    /// Consumes `self` by value, enqueues asynchronous H2D DMA on `stream`, and transitions
    /// into [`InFlightSlot`] (statically revoking all host I/Q slice accessors!).
    #[inline]
    pub fn submit_h2d(mut self, stream: &CudaStream) -> Result<InFlightSlot<'pool>, CudaError> {
        self.pool.buffers[self.slot_id].submit_h2d(&stream.raw)?;
        let next = KymaraSlot {
            pool: self.pool,
            slot_id: self.slot_id,
            seq: self.seq,
            profile_id: self.profile_id,
            transferred: false,
            _state: PhantomData,
        };
        self.transferred = true;
        Ok(next)
    }

    /// Consumes `self` by value and launches a pre-captured `[H2D -> TensorRT enqueueV3 -> D2H]`
    /// CUDA Graph on `stream` in **one single driver call**, transitioning directly to [`InFlightSlot`].
    #[inline]
    pub fn launch_captured_graph(
        mut self,
        graph: &CapturedSlotGraph<'_, 'pool>,
        stream: &CudaStream,
    ) -> Result<InFlightSlot<'pool>, CudaError> {
        if graph.slot_index() != self.slot_id || !core::ptr::eq(graph.pool(), self.pool) {
            return Err(CudaError {
                code: -20,
                context: "CapturedSlotGraph slot_id or pool mismatch",
            });
        }
        let profile_id = graph.profile_id();
        graph.raw_launch(&self.pool.buffers[self.slot_id], &stream.raw)?;
        let next = KymaraSlot {
            pool: self.pool,
            slot_id: self.slot_id,
            seq: self.seq,
            profile_id,
            transferred: false,
            _state: PhantomData,
        };
        self.transferred = true;
        Ok(next)
    }
}

impl<'pool> InFlightSlot<'pool> {
    /// Enqueues asynchronous D2H transfer of demapped output LLRs and records the completion event.
    #[inline]
    pub fn enqueue_d2h(&mut self, stream: &CudaStream) -> Result<(), CudaError> {
        self.pool.buffers[self.slot_id].enqueue_d2h(&stream.raw)
    }

    /// Non-blocking `cudaEventQuery` check (`true` when GPU execution + D2H DMA have retired).
    #[inline]
    pub fn is_ready(&self) -> Result<bool, CudaError> {
        self.pool.buffers[self.slot_id].is_ready()
    }

    /// Consumes `self` by value, synchronizes the completion `CudaEvent`, and unlocks [`CompletedSlot`].
    #[inline]
    pub fn synchronize(mut self) -> Result<CompletedSlot<'pool>, CudaError> {
        self.pool.buffers[self.slot_id].synchronize()?;
        let next = KymaraSlot {
            pool: self.pool,
            slot_id: self.slot_id,
            seq: self.seq,
            profile_id: self.profile_id,
            transferred: false,
            _state: PhantomData,
        };
        self.transferred = true;
        Ok(next)
    }
}

impl<'pool> CompletedSlot<'pool> {
    /// Zero-copy read-only view of demapped `f32` soft Log-Likelihood Ratios (`[1, N_sym, N_sc, M]`).
    #[inline]
    pub fn as_llr_slice(&self) -> &[f32] {
        self.pool.buffers[self.slot_id].llr_f32_slice()
    }

    /// Zero-copy read-only view of demapped `F16` soft Log-Likelihood Ratios (`[1, N_sym, N_sc, M]`).
    #[inline]
    pub fn as_llr_f16_slice(&self) -> &[F16] {
        self.pool.buffers[self.slot_id].llr_f16_slice()
    }

    /// Directly transitions back to [`PinnedSlot`] without touching the SPSC index ring (`0` atomics).
    #[inline]
    pub fn recycle(mut self) -> PinnedSlot<'pool> {
        let next = KymaraSlot {
            pool: self.pool,
            slot_id: self.slot_id,
            seq: 0,
            profile_id: 0,
            transferred: false,
            _state: PhantomData,
        };
        self.transferred = true;
        next
    }
}

impl<S: SlotState> Drop for KymaraSlot<'_, S> {
    fn drop(&mut self) {
        if !self.transferred {
            if S::NEEDS_SYNC_ON_DROP {
                // Defensive unwind safety: never recycle an in-flight slot before active PCIe DMA completes!
                let _ = self.pool.buffers[self.slot_id].synchronize();
            }
            self.pool.buffers[self.slot_id].release_lease();
            self.pool.ring.push(self.slot_id);
        }
    }
}
