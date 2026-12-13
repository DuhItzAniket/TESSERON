//! Multi-stream, out-of-order bitmask-harvested Class-A Neural PHY execution pipeline.
//!
//! Resolves `BorrowPHY`'s FIFO `VecDeque` head-of-line retirement stall: up to 16 non-blocking
//! CUDA streams are tracked in a `u16` active bitmask. `drain_ready` probes every active stream
//! via hardware bit-scanning (`trailing_zeros()`) and retires fast `LoS-Shallow` slots immediately
//! even if an earlier `NLoS-DeepRx` stream is still executing on the GPU (`0` heap allocations).

#![forbid(unsafe_code)]

use std::time::{Duration, Instant};

use crate::engine_bank::{
    CapturedSlotGraph, EngineError, KymaraEngineBank, KymaraProfileId, TrtExecContext,
    NUM_KYMARA_PROFILES,
};
use crate::ffi::CudaError;
use crate::grid::{SampleDtype, F16};
use crate::slot::{CompletedSlot, CudaStream, InFlightSlot, KymaraSlotPool, PinnedSlot};

/// Maximum concurrent non-blocking CUDA streams managed by [`KymaraPipeline`] (`u16` bitmask).
pub const MAX_PIPELINE_STREAMS: usize = 16;

/// Configuration for [`KymaraPipeline`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KymaraPipelineConfig {
    /// Number of concurrent CUDA streams (`1..=16`, default `3` triple-buffered).
    pub num_streams: usize,
    /// Pre-capture `[H2D -> TensorRT enqueueV3 -> D2H]` CUDA Graphs for every `(stream, profile, slot)` at startup.
    pub use_cuda_graphs: bool,
}

impl Default for KymaraPipelineConfig {
    fn default() -> Self {
        Self {
            num_streams: 3,
            use_cuda_graphs: true,
        }
    }
}

/// Errors returned by [`KymaraPipeline`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PipelineError {
    InvalidStreamCount,
    DtypeMismatch {
        expected: SampleDtype,
        requested: SampleDtype,
    },
    Cuda(CudaError),
    Engine(EngineError),
}

/// Retired slot bundle emitted upon GPU event completion.
pub struct CompletedOutput<'pool> {
    pub slot: CompletedSlot<'pool>,
    pub latency: Duration,
    pub stream_idx: usize,
    pub profile: KymaraProfileId,
    pub used_cuda_graph: bool,
}

/// Outcome of an open-loop or closed-loop slot submission (`0` heap allocations).
pub enum SubmitOutcome {
    /// Slot was enqueued onto `stream_idx` with `retired_before_submit` previously finished slots drained.
    Enqueued {
        stream_idx: usize,
        retired_count: usize,
    },
    /// Open-loop admission control dropped frame immediately because all streams or pool slots were busy.
    FrameDropped { seq: u64, retired_count: usize },
}

struct InFlightEntry<'pool> {
    slot: InFlightSlot<'pool>,
    scheduled_at: Instant,
    profile: KymaraProfileId,
    used_cuda_graph: bool,
}

struct StreamLane<'bank, 'pool> {
    stream: CudaStream,
    contexts: [TrtExecContext<'bank>; NUM_KYMARA_PROFILES],
    /// Optional pre-captured CUDA Graphs indexed as `[profile_idx][slot_idx]`.
    graphs: Option<[Box<[CapturedSlotGraph<'bank, 'pool>]>; NUM_KYMARA_PROFILES]>,
    in_flight: Option<InFlightEntry<'pool>>,
}

/// Zero-allocation, out-of-order multi-stream Class-A Neural PHY orchestrator.
pub struct KymaraPipeline<'pool, 'bank> {
    pool: &'pool KymaraSlotPool,
    bank: &'bank KymaraEngineBank,
    lanes: Box<[StreamLane<'bank, 'pool>]>,
    /// Bit `k` is `1` iff `lanes[k].in_flight.is_some()`.
    active_stream_mask: u16,
    all_streams_mask: u16,
    frames_submitted: u64,
    frames_completed: u64,
    frames_dropped: u64,
}

impl<'pool, 'bank> KymaraPipeline<'pool, 'bank> {
    /// Initializes streams, per-profile `IExecutionContext`s, and (if configured) pre-captures
    /// all `(stream, profile, slot)` CUDA Graphs once upfront (`0` steady-state allocations).
    pub fn new(
        pool: &'pool KymaraSlotPool,
        bank: &'bank KymaraEngineBank,
        cfg: KymaraPipelineConfig,
    ) -> Result<Self, PipelineError> {
        if cfg.num_streams == 0 || cfg.num_streams > MAX_PIPELINE_STREAMS {
            return Err(PipelineError::InvalidStreamCount);
        }
        if pool.shape() != bank.shape() || pool.dtype() != bank.dtype() {
            return Err(PipelineError::Engine(
                EngineError::SlotCompatibilityMismatch,
            ));
        }

        let mut lanes = Vec::with_capacity(cfg.num_streams);
        for _ in 0..cfg.num_streams {
            let stream = CudaStream::new().map_err(PipelineError::Cuda)?;
            let mut ctx0 = bank
                .engine(KymaraProfileId::LosShallow)
                .create_context()
                .map_err(PipelineError::Engine)?;
            let mut ctx1 = bank
                .engine(KymaraProfileId::NlosDeepRx)
                .create_context()
                .map_err(PipelineError::Engine)?;
            let mut ctx2 = bank
                .engine(KymaraProfileId::HighDopplerDeepRx)
                .create_context()
                .map_err(PipelineError::Engine)?;

            let graphs = if cfg.use_cuda_graphs {
                let g0 = Self::capture_all_slots(&mut ctx0, pool, &stream)?;
                let g1 = Self::capture_all_slots(&mut ctx1, pool, &stream)?;
                let g2 = Self::capture_all_slots(&mut ctx2, pool, &stream)?;
                Some([g0, g1, g2])
            } else {
                None
            };

            lanes.push(StreamLane {
                stream,
                contexts: [ctx0, ctx1, ctx2],
                graphs,
                in_flight: None,
            });
        }

        let all_streams_mask = if cfg.num_streams == 16 {
            u16::MAX
        } else {
            (1u16 << cfg.num_streams) - 1
        };

        Ok(Self {
            pool,
            bank,
            lanes: lanes.into_boxed_slice(),
            active_stream_mask: 0,
            all_streams_mask,
            frames_submitted: 0,
            frames_completed: 0,
            frames_dropped: 0,
        })
    }

    fn capture_all_slots(
        ctx: &mut TrtExecContext<'bank>,
        pool: &'pool KymaraSlotPool,
        stream: &CudaStream,
    ) -> Result<Box<[CapturedSlotGraph<'bank, 'pool>]>, PipelineError> {
        let mut vec = Vec::with_capacity(pool.capacity());
        for slot_idx in 0..pool.capacity() {
            let g = ctx
                .capture_slot_graph(pool, slot_idx, stream)
                .map_err(PipelineError::Engine)?;
            vec.push(g);
        }
        Ok(vec.into_boxed_slice())
    }

    /// Out-of-order bitmask event harvester: scans every active stream via `trailing_zeros()`
    /// and retires any completed slot immediately without FIFO head-of-line blocking (`0` allocs).
    #[inline]
    pub fn drain_ready<F>(&mut self, mut on_complete: F) -> Result<usize, PipelineError>
    where
        F: FnMut(CompletedOutput<'pool>),
    {
        let mut mask = self.active_stream_mask;
        let mut retired = 0usize;

        while mask != 0 {
            let stream_idx = mask.trailing_zeros() as usize;
            mask &= mask - 1; // Clear lowest set bit

            let is_done = match &self.lanes[stream_idx].in_flight {
                Some(entry) => entry.slot.is_ready().map_err(PipelineError::Cuda)?,
                None => false,
            };

            if is_done {
                let entry = self.lanes[stream_idx].in_flight.take().unwrap();
                self.active_stream_mask &= !(1u16 << stream_idx);
                let completed_slot = entry.slot.synchronize().map_err(PipelineError::Cuda)?;
                let latency = entry.scheduled_at.elapsed();
                self.frames_completed += 1;
                retired += 1;
                on_complete(CompletedOutput {
                    slot: completed_slot,
                    latency,
                    stream_idx,
                    profile: entry.profile,
                    used_cuda_graph: entry.used_cuda_graph,
                });
            }
        }
        Ok(retired)
    }

    /// Non-blocking open-loop FP16 slot submission selecting `profile` dynamically per TTI (`0` allocs).
    ///
    /// Measures latency against `scheduled_at` to prevent coordinated omission.
    #[inline]
    pub fn try_submit_open_loop_f16<Fill, Done>(
        &mut self,
        seq: u64,
        profile: KymaraProfileId,
        scheduled_at: Instant,
        fill_iq: Fill,
        on_complete: Done,
    ) -> Result<SubmitOutcome, PipelineError>
    where
        Fill: FnOnce(&mut [F16]),
        Done: FnMut(CompletedOutput<'pool>),
    {
        if self.pool.dtype() != SampleDtype::F16 {
            return Err(PipelineError::DtypeMismatch {
                expected: self.pool.dtype(),
                requested: SampleDtype::F16,
            });
        }
        self.try_submit_open_loop(
            seq,
            profile,
            scheduled_at,
            |pinned| fill_iq(pinned.as_iq_f16_mut_slice()),
            on_complete,
        )
    }

    /// Non-blocking open-loop slot submission (`F16` or `F32`) giving full [`PinnedSlot`] access
    /// (supporting both zero-copy I/Q population and pre-DMA `tap_iq_into_zevrik` for `Kovara`)
    /// before launching the selected `profile` via CUDA Graph or `enqueueV3` (`0` heap allocations).
    #[inline]
    pub fn try_submit_open_loop<Fill, Done>(
        &mut self,
        seq: u64,
        profile: KymaraProfileId,
        scheduled_at: Instant,
        fill_slot: Fill,
        on_complete: Done,
    ) -> Result<SubmitOutcome, PipelineError>
    where
        Fill: FnOnce(&mut PinnedSlot<'pool>),
        Done: FnMut(CompletedOutput<'pool>),
    {
        let retired_count = self.drain_ready(on_complete)?;

        let idle_mask = (!self.active_stream_mask) & self.all_streams_mask;
        if idle_mask == 0 {
            self.frames_dropped += 1;
            return Ok(SubmitOutcome::FrameDropped { seq, retired_count });
        }
        let Some(mut pinned) = self.pool.try_acquire() else {
            self.frames_dropped += 1;
            return Ok(SubmitOutcome::FrameDropped { seq, retired_count });
        };

        let stream_idx = idle_mask.trailing_zeros() as usize;
        pinned.set_seq(seq);
        pinned.set_profile_id(profile as u8);
        fill_slot(&mut pinned);

        let lane = &mut self.lanes[stream_idx];
        let p_idx = profile.as_index();
        let slot_idx = pinned.slot_index();

        let (in_flight, used_cuda_graph) = if let Some(graphs) = &lane.graphs {
            let g = &graphs[p_idx][slot_idx];
            let inflight = pinned
                .launch_captured_graph(g, &lane.stream)
                .map_err(PipelineError::Cuda)?;
            (inflight, true)
        } else {
            let mut inflight = pinned
                .submit_h2d(&lane.stream)
                .map_err(PipelineError::Cuda)?;
            lane.contexts[p_idx]
                .enqueue_slot(&mut inflight, &lane.stream)
                .map_err(PipelineError::Engine)?;
            inflight
                .enqueue_d2h(&lane.stream)
                .map_err(PipelineError::Cuda)?;
            (inflight, false)
        };

        lane.in_flight = Some(InFlightEntry {
            slot: in_flight,
            scheduled_at,
            profile,
            used_cuda_graph,
        });
        self.active_stream_mask |= 1u16 << stream_idx;
        self.frames_submitted += 1;

        Ok(SubmitOutcome::Enqueued {
            stream_idx,
            retired_count,
        })
    }

    /// Synchronizes and retires all remaining in-flight streams (for clean shutdown or test teardown).
    pub fn flush<F>(&mut self, mut on_complete: F) -> Result<usize, PipelineError>
    where
        F: FnMut(CompletedOutput<'pool>),
    {
        let mut mask = self.active_stream_mask;
        let mut retired = 0usize;
        while mask != 0 {
            let stream_idx = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if let Some(entry) = self.lanes[stream_idx].in_flight.take() {
                self.active_stream_mask &= !(1u16 << stream_idx);
                let completed_slot = entry.slot.synchronize().map_err(PipelineError::Cuda)?;
                let latency = entry.scheduled_at.elapsed();
                self.frames_completed += 1;
                retired += 1;
                on_complete(CompletedOutput {
                    slot: completed_slot,
                    latency,
                    stream_idx,
                    profile: entry.profile,
                    used_cuda_graph: entry.used_cuda_graph,
                });
            }
        }
        Ok(retired)
    }

    #[inline]
    pub const fn bank(&self) -> &'bank KymaraEngineBank {
        self.bank
    }

    #[inline]
    pub const fn frames_submitted(&self) -> u64 {
        self.frames_submitted
    }

    #[inline]
    pub const fn frames_completed(&self) -> u64 {
        self.frames_completed
    }

    #[inline]
    pub const fn frames_dropped(&self) -> u64 {
        self.frames_dropped
    }
}
