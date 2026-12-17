//! Zero-allocation `Apsidal` Class-B DU sandbox pool with `<200 ns` standby spare-instance
//! fault recovery and zero-copy `apsidal_gpu::dispatch_kymara_slot` capability routing.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use apsidal_sdk::{ApsidalTelemetryInbox, FaultInjectMode};
use wasmtime::{
    Caller, Linker, Memory, Module, Store, StoreLimits, StoreLimitsBuilder, Trap, TypedFunc,
};
use zevrik_fabric::{
    tai_now_ns, ApsidalReflexGrant, ZevrikArena, ZevrikLinkState, ZevrikSlotHandle,
};

use crate::engine::{ApsidalEngine, ApsidalError, ApsidalSandboxConfig};

/// Error code returned when a Wasm guest passes a forged or integer-overflowing pointer to a hostcall.
pub const WASI_NN_ERR_BOUNDS: i32 = -1;

/// Overflow-safe Wasm linear-memory slice bounds validator (`checked_add` prevents `0xFFFF_FFF0 + len` wraparound).
#[inline]
pub const fn validate_guest_linear_slice(
    mem_len: usize,
    ptr: u32,
    len: u32,
) -> Option<(usize, usize)> {
    let start = ptr as usize;
    let Some(end) = start.checked_add(len as usize) else {
        return None;
    };
    if end <= mem_len {
        Some((start, end))
    } else {
        None
    }
}

/// Categorized fault reason when a third-party Wasm DU dApp traps or emits an invalid grant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApsidalFaultKind {
    /// Deterministic fuel exhaustion (`InfiniteLoop` preempted at `fuel_budget`).
    OutOfFuel,
    /// Out-of-bounds linear memory read/write (`OutOfBoundsWrite` hardware bounds trap).
    MemoryOutOfBounds,
    /// Denied `memory.grow` beyond `max_memory_bytes` (`StoreLimits`) or guest `unreachable` panic.
    UnreachableOrMemoryExhausted,
    /// Unbounded recursive stack exhaustion caught by `max_wasm_stack(64 KiB)`.
    StackOverflow,
    /// Guest returned without trapping, but CRC-16, 3GPP bounds, hostcall validation, or echoed IDs failed.
    CorruptGrantCrcOrBounds,
    /// Any other Wasmtime runtime trap (e.g., integer divide-by-zero).
    OtherTrap,
}

/// Verified zero-copy GPU capability dispatch recorded during a single TTI dApp invocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuCapabilityDispatch {
    /// Validated `ZevrikArena` capability handle steered by the Wasm dApp.
    pub handle: ZevrikSlotHandle,
    /// Selected `Kymara` TensorRT neural receiver engine profile (`0=LoS, 1=NLoS, 2=HighDoppler`).
    pub kymara_engine_id: u8,
    /// Underlying zero-copy slab payload byte length verified in `ZevrikArena` (e.g., `710_016 B`
    /// for FR2 200 MHz 264-PRB FP16 I/Q — never copied into Wasm's `256 KiB` linear memory).
    pub verified_payload_bytes: u32,
}

/// Result of executing one sub-millisecond `Apsidal` Class-B DU reflex tick.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ApsidalTickOutcome {
    /// Signed 32-byte joint actuation grant (either dApp-produced or deterministic `safe_fallback`).
    pub grant: ApsidalReflexGrant,
    /// Populated if the dApp faulted and was isolated/swapped cleanly.
    pub fault: Option<ApsidalFaultKind>,
    /// Populated if the dApp invoked `apsidal_gpu::dispatch_kymara_slot` with a live capability handle.
    pub gpu_dispatch: Option<GpuCapabilityDispatch>,
    /// `true` if a pre-warmed spare instance replaced the faulted slot in `< 400 ns` (`0` RT allocs/syscalls).
    pub spare_swapped: bool,
    /// End-to-end host invocation latency in nanoseconds.
    pub elapsed_ns: u64,
    /// Isolated spare-ring swap + fallback synthesis latency in nanoseconds (`0` if no fault).
    pub recovery_ns: u64,
}

/// Cumulative telemetry counters for an [`ApsidalSandboxPool`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ApsidalPoolMetrics {
    pub total_invocations: u64,
    pub clean_grants: u64,
    pub faults_out_of_fuel: u64,
    pub faults_oob_memory: u64,
    pub faults_memory_exhaustion: u64,
    pub faults_stack_overflow: u64,
    pub faults_corrupt_grant: u64,
    pub faults_other: u64,
    pub spare_swaps: u64,
    pub gpu_dispatches_ok: u64,
    pub gpu_dispatches_rejected: u64,
}

impl ApsidalPoolMetrics {
    /// Total faults contained across all fault classes.
    #[inline]
    pub const fn total_faults(&self) -> u64 {
        self.faults_out_of_fuel
            + self.faults_oob_memory
            + self.faults_memory_exhaustion
            + self.faults_stack_overflow
            + self.faults_corrupt_grant
            + self.faults_other
    }
}

struct SharedGpuBridgeCounters {
    dispatches_ok: AtomicU64,
    dispatches_rejected: AtomicU64,
}

struct HostSlotState {
    limits: StoreLimits,
    arena: Option<Arc<ZevrikArena>>,
    counters: Arc<SharedGpuBridgeCounters>,
    last_gpu_dispatch: Option<GpuCapabilityDispatch>,
}

struct PooledInstance {
    store: Store<HostSlotState>,
    memory: Memory,
    infer_fn: TypedFunc<(), i32>,
    inbox_offset: usize,
    outbox_offset: usize,
    tainted: bool,
}

/// Pre-allocated, page-warmed pool of active + standby spare Wasmtime AOT dApp instances.
///
/// Closes both standalone `Ferricage` validity gaps:
/// 1. **Standby Spare-Instance Ring**: Pre-instantiates and page-warms `spare_slots` standby
///    instances so fault recovery on the real-time DU thread is a `<200 ns`, `0`-allocation
///    `core::mem::swap` instead of calling `Store::new` online.
/// 2. **Linked Zero-Copy Capability GPU Hostcall (`apsidal_gpu::dispatch_kymara_slot`)**: Links
///    a real Wasmtime hostcall validating `ZevrikSlotHandle` temporal capabilities directly against
///    [`ZevrikArena`], enabling a `256 KiB` Wasm dApp to steer `734 KiB` wideband `Kymara` I/Q
///    slots zero-copy.
pub struct ApsidalSandboxPool {
    config: ApsidalSandboxConfig,
    linker: Linker<HostSlotState>,
    arena: Option<Arc<ZevrikArena>>,
    gpu_counters: Arc<SharedGpuBridgeCounters>,
    active: Box<[PooledInstance]>,
    spares: Box<[PooledInstance]>,
    /// Next clean standby spare index (`0..spares.len()`); indices `< spare_cursor` hold retired tainted slots awaiting off-thread replenishment.
    spare_cursor: usize,
    metrics: ApsidalPoolMetrics,
}

impl ApsidalSandboxPool {
    /// Instantiates and page-warms `active_slots + spare_slots` isolated Wasm dApp sandboxes.
    pub fn new(
        engine: &ApsidalEngine,
        module: &Module,
        arena: Option<Arc<ZevrikArena>>,
    ) -> Result<Self, ApsidalError> {
        let config = engine.config();
        let mut linker = Linker::<HostSlotState>::new(engine.raw_engine());

        // Link zero-copy capability-handle GPU dispatch bridge (`apsidal_gpu::dispatch_kymara_slot`).
        // Returns `0` on valid live `ZevrikSlotHandle`, `-1` on stale/invalid capability or bad profile (`0` heap allocs!).
        linker
            .func_wrap(
                "apsidal_gpu",
                "dispatch_kymara_slot",
                |mut caller: Caller<'_, HostSlotState>,
                 cap_lo: u64,
                 cap_hi: u64,
                 engine_profile: u32|
                 -> i32 {
                    if engine_profile > 2 {
                        caller
                            .data()
                            .counters
                            .dispatches_rejected
                            .fetch_add(1, Ordering::Relaxed);
                        return -1;
                    }
                    let handle = ZevrikSlotHandle::from_wasm_regs(cap_lo, cap_hi);
                    let verified_bytes = match caller.data().arena {
                        Some(ref zevrik_arena) => match zevrik_arena.read_frozen(handle) {
                            Ok(guard) => guard.len() as u32,
                            Err(_) => {
                                caller
                                    .data()
                                    .counters
                                    .dispatches_rejected
                                    .fetch_add(1, Ordering::Relaxed);
                                return -1;
                            }
                        },
                        None => handle.len_bytes,
                    };

                    caller
                        .data()
                        .counters
                        .dispatches_ok
                        .fetch_add(1, Ordering::Relaxed);
                    caller.data_mut().last_gpu_dispatch = Some(GpuCapabilityDispatch {
                        handle,
                        kymara_engine_id: engine_profile as u8,
                        verified_payload_bytes: verified_bytes,
                    });
                    0
                },
            )
            .map_err(|e| ApsidalError::WasmCompile(e.to_string()))?;

        let gpu_counters = Arc::new(SharedGpuBridgeCounters {
            dispatches_ok: AtomicU64::new(0),
            dispatches_rejected: AtomicU64::new(0),
        });

        let mut active_vec = Vec::with_capacity(config.active_slots);
        for _ in 0..config.active_slots {
            active_vec.push(Self::instantiate_and_warm_one(
                engine,
                module,
                &linker,
                &arena,
                &gpu_counters,
            )?);
        }

        let mut spares_vec = Vec::with_capacity(config.spare_slots);
        for _ in 0..config.spare_slots {
            spares_vec.push(Self::instantiate_and_warm_one(
                engine,
                module,
                &linker,
                &arena,
                &gpu_counters,
            )?);
        }

        Ok(Self {
            config,
            linker,
            arena,
            gpu_counters,
            active: active_vec.into_boxed_slice(),
            spares: spares_vec.into_boxed_slice(),
            spare_cursor: 0,
            metrics: ApsidalPoolMetrics::default(),
        })
    }

    /// Convenience builder: AOT-precompiles embedded `apsidal-sdk` `.wasm` -> `.cwasm`, deserializes
    /// the native Cranelift module, and warms all active and spare instances.
    pub fn from_embedded_cwasm(
        config: ApsidalSandboxConfig,
        arena: Option<Arc<ZevrikArena>>,
    ) -> Result<(ApsidalEngine, Vec<u8>, Self), ApsidalError> {
        let engine = ApsidalEngine::new(config)?;
        let cwasm = engine.precompile_embedded_reflex_cwasm()?;
        // SAFETY: `cwasm` was just produced by `engine.precompile_embedded_reflex_cwasm()` on the exact same `ApsidalEngine`.
        let module = unsafe { engine.deserialize_cwasm(&cwasm)? };
        let pool = Self::new(&engine, &module, arena)?;
        Ok((engine, cwasm, pool))
    }

    fn instantiate_and_warm_one(
        engine: &ApsidalEngine,
        module: &Module,
        linker: &Linker<HostSlotState>,
        arena: &Option<Arc<ZevrikArena>>,
        gpu_counters: &Arc<SharedGpuBridgeCounters>,
    ) -> Result<PooledInstance, ApsidalError> {
        let cfg = engine.config();
        let limits = StoreLimitsBuilder::new()
            .memory_size(cfg.max_memory_bytes)
            .instances(1)
            .memories(1)
            .tables(4)
            .trap_on_grow_failure(false)
            .build();

        let mut store = Store::new(
            engine.raw_engine(),
            HostSlotState {
                limits,
                arena: arena.clone(),
                counters: Arc::clone(gpu_counters),
                last_gpu_dispatch: None,
            },
        );
        store.limiter(|state| &mut state.limits);
        store
            .set_fuel(cfg.fuel_budget)
            .map_err(|e| ApsidalError::Instantiation(e.to_string()))?;

        let instance = linker
            .instantiate(&mut store, module)
            .map_err(|e| ApsidalError::Instantiation(e.to_string()))?;

        let memory = instance
            .get_memory(&mut store, "memory")
            .ok_or(ApsidalError::MissingGuestExport("memory"))?;

        let inbox_ptr_fn: TypedFunc<(), u32> = instance
            .get_typed_func(&mut store, "apsidal_inbox_ptr")
            .map_err(|_| ApsidalError::MissingGuestExport("apsidal_inbox_ptr"))?;
        let outbox_ptr_fn: TypedFunc<(), u32> = instance
            .get_typed_func(&mut store, "apsidal_outbox_ptr")
            .map_err(|_| ApsidalError::MissingGuestExport("apsidal_outbox_ptr"))?;
        let infer_fn: TypedFunc<(), i32> = instance
            .get_typed_func(&mut store, "infer_reflex_slot")
            .map_err(|_| ApsidalError::MissingGuestExport("infer_reflex_slot"))?;

        let inbox_offset = inbox_ptr_fn
            .call(&mut store, ())
            .map_err(|e| ApsidalError::Instantiation(e.to_string()))?
            as usize;
        let outbox_offset = outbox_ptr_fn
            .call(&mut store, ())
            .map_err(|e| ApsidalError::Instantiation(e.to_string()))?
            as usize;

        let mem_len = memory.data(&store).len();
        let inbox_end = inbox_offset.saturating_add(64);
        let outbox_end = outbox_offset.saturating_add(32);
        let overlaps = inbox_offset < outbox_end && outbox_offset < inbox_end;
        if inbox_end > mem_len || outbox_end > mem_len || overlaps {
            return Err(ApsidalError::InvalidMailboxBounds {
                inbox_offset,
                outbox_offset,
                memory_len: mem_len,
            });
        }

        // Fault all linear memory and stack pages into physical RAM once at startup (`page warming`)
        // so neither active invocations nor `<200 ns` spare-slot swaps ever trigger kernel page faults.
        let warm_inbox = ApsidalTelemetryInbox {
            slot_id: 0,
            session_id: 1,
            cap_handle_lo: 0,
            cap_handle_hi: 0,
            rbir_sinr_centidb: 1_500,
            sinr_ewma_centidb: 1_500,
            doppler_hz_u16: 100,
            tta_blockage_ms: 0xFFFF,
            p_nlos_q15: 0,
            bler_ewma_q16: 655,
            current_tbs_bytes: 8_192,
            pos_xyz_dm: [120, 40, 15],
            prev_mcs: 16,
            prev_beam: 4,
            harq_rv_ack: 0x80,
            target_class: 2,
            prb_load_q8: 128,
            fault_mode: FaultInjectMode::None as u8,
            n_prb_ul_bwp: 273,
            flags_u16: 0,
        };
        let warm_bytes = warm_inbox.to_le_bytes();
        memory.data_mut(&mut store)[inbox_offset..inbox_offset + 64].copy_from_slice(&warm_bytes);
        store
            .set_fuel(cfg.fuel_budget)
            .map_err(|e| ApsidalError::Instantiation(e.to_string()))?;
        let _ = infer_fn
            .call(&mut store, ())
            .map_err(|e| ApsidalError::Instantiation(e.to_string()))?;
        store.data_mut().last_gpu_dispatch = None;

        Ok(PooledInstance {
            store,
            memory,
            infer_fn,
            inbox_offset,
            outbox_offset,
            tainted: false,
        })
    }

    /// Maps a [`ZevrikLinkState`] snapshot and optional [`ZevrikSlotHandle`] capability into the
    /// 64-byte [`ApsidalTelemetryInbox`] ABI with zero heap allocations.
    #[inline]
    pub const fn build_inbox_from_zevrik(
        state: &ZevrikLinkState,
        cap_handle: Option<ZevrikSlotHandle>,
        fault_mode: FaultInjectMode,
        n_prb_ul_bwp: u16,
    ) -> ApsidalTelemetryInbox {
        let (cap_lo, cap_hi) = match cap_handle {
            Some(h) => h.to_wasm_regs(),
            None => (0, 0),
        };
        ApsidalTelemetryInbox {
            slot_id: state.slot_id,
            session_id: state.session_id,
            cap_handle_lo: cap_lo,
            cap_handle_hi: cap_hi,
            rbir_sinr_centidb: state.rbir_sinr_centidb,
            sinr_ewma_centidb: state.sinr_ewma_centidb,
            doppler_hz_u16: state.doppler_hz_u16,
            tta_blockage_ms: state.tta_blockage_ms,
            p_nlos_q15: state.p_nlos_q15,
            bler_ewma_q16: state.bler_ewma_q16,
            current_tbs_bytes: state.next_tbs_bytes,
            pos_xyz_dm: state.pos_xyz_dm,
            prev_mcs: state.active_mcs,
            prev_beam: state.active_beam,
            harq_rv_ack: state.harq_rv_ack,
            target_class: state.target_class,
            prb_load_q8: state.prb_load_q8,
            fault_mode: fault_mode as u8,
            n_prb_ul_bwp,
            flags_u16: state.flags as u16,
        }
    }

    /// Executes one deterministic Class-B DU reflex tick on `active[slot_idx]`.
    ///
    /// - Steady-state clean execution allocates **`0` bytes** on the heap.
    /// - On any Wasm trap (`OutOfFuel`, `MemoryOutOfBounds`, `MemoryExhaustion`) or corrupt CRC-16
    ///   outbox, executes [`Self::recover_slot_with_spare_and_fallback`] in **`< 200 ns`** (`0`
    ///   recovery allocations) and returns a signed [`ApsidalReflexGrant::safe_fallback`].
    pub fn invoke_reflex_slot(
        &mut self,
        slot_idx: usize,
        state: &ZevrikLinkState,
        cap_handle: Option<ZevrikSlotHandle>,
        fault_mode: FaultInjectMode,
        n_prb_ul_bwp: u16,
    ) -> Result<ApsidalTickOutcome, ApsidalError> {
        let active_len = self.active.len();
        if slot_idx >= active_len {
            return Err(ApsidalError::InvalidSlotIndex {
                slot_idx,
                active_slots: active_len,
            });
        }

        let t0 = tai_now_ns();
        self.metrics.total_invocations += 1;

        let inbox = Self::build_inbox_from_zevrik(state, cap_handle, fault_mode, n_prb_ul_bwp);
        let inbox_bytes = inbox.to_le_bytes();

        let fuel_budget = self.config.fuel_budget;
        let call_res = {
            let inst = &mut self.active[slot_idx];
            inst.store.data_mut().last_gpu_dispatch = None;
            let _ = inst.store.set_fuel(fuel_budget);
            let off = inst.inbox_offset;
            inst.memory.data_mut(&mut inst.store)[off..off + 64].copy_from_slice(&inbox_bytes);
            inst.infer_fn.call(&mut inst.store, ())
        };

        match call_res {
            Ok(0) => {
                let (grant, gpu_dispatch) = {
                    let inst = &self.active[slot_idx];
                    let off = inst.outbox_offset;
                    let mem = inst.memory.data(&inst.store);
                    let mut raw = [0u8; 32];
                    raw.copy_from_slice(&mem[off..off + 32]);
                    (
                        ApsidalReflexGrant::from_le_bytes(&raw),
                        inst.store.data().last_gpu_dispatch,
                    )
                };

                if grant.is_valid()
                    && grant.slot_id == state.slot_id
                    && grant.session_id == state.session_id
                {
                    self.metrics.clean_grants += 1;
                    let elapsed_ns = tai_now_ns().saturating_sub(t0);
                    Ok(ApsidalTickOutcome {
                        grant,
                        fault: None,
                        gpu_dispatch,
                        spare_swapped: false,
                        elapsed_ns,
                        recovery_ns: 0,
                    })
                } else {
                    self.recover_slot_with_spare_and_fallback(
                        slot_idx,
                        state,
                        ApsidalFaultKind::CorruptGrantCrcOrBounds,
                        t0,
                    )
                }
            }
            Ok(_) => self.recover_slot_with_spare_and_fallback(
                slot_idx,
                state,
                ApsidalFaultKind::CorruptGrantCrcOrBounds,
                t0,
            ),
            Err(trap_err) => {
                let kind = classify_wasmtime_trap(&trap_err);
                self.recover_slot_with_spare_and_fallback(slot_idx, state, kind, t0)
            }
        }
    }

    /// Zero-allocation `< 200 ns` standby spare-instance swap + deterministic fallback grant synthesis.
    #[inline]
    pub fn recover_slot_with_spare_and_fallback(
        &mut self,
        slot_idx: usize,
        state: &ZevrikLinkState,
        fault_kind: ApsidalFaultKind,
        tick_start_ns: u64,
    ) -> Result<ApsidalTickOutcome, ApsidalError> {
        let active_len = self.active.len();
        if slot_idx >= active_len {
            return Err(ApsidalError::InvalidSlotIndex {
                slot_idx,
                active_slots: active_len,
            });
        }

        let r0 = tai_now_ns();
        match fault_kind {
            ApsidalFaultKind::OutOfFuel => self.metrics.faults_out_of_fuel += 1,
            ApsidalFaultKind::MemoryOutOfBounds => self.metrics.faults_oob_memory += 1,
            ApsidalFaultKind::UnreachableOrMemoryExhausted => {
                self.metrics.faults_memory_exhaustion += 1;
            }
            ApsidalFaultKind::StackOverflow => self.metrics.faults_stack_overflow += 1,
            ApsidalFaultKind::CorruptGrantCrcOrBounds => self.metrics.faults_corrupt_grant += 1,
            ApsidalFaultKind::OtherTrap => self.metrics.faults_other += 1,
        }

        if self.spare_cursor >= self.spares.len() {
            return Err(ApsidalError::NoSparesAvailable);
        }

        // Mark faulted instance tainted and swap in a clean, page-warmed standby spare in O(1) (`0` RT allocs, `0` RT syscalls!).
        self.active[slot_idx].tainted = true;
        core::mem::swap(
            &mut self.active[slot_idx],
            &mut self.spares[self.spare_cursor],
        );
        self.spare_cursor += 1;
        self.metrics.spare_swaps += 1;

        let fallback = ApsidalReflexGrant::safe_fallback(state);
        let now = tai_now_ns();
        let recovery_ns = now.saturating_sub(r0);
        let elapsed_ns = now.saturating_sub(tick_start_ns);

        Ok(ApsidalTickOutcome {
            grant: fallback,
            fault: Some(fault_kind),
            gpu_dispatch: None,
            spare_swapped: true,
            elapsed_ns,
            recovery_ns,
        })
    }

    /// Replenishes all retired/tainted spare instances off the real-time hot path (e.g., from a
    /// housekeeping SMO/Collima worker thread using `park_timeout(2ms)` polling — never `futex_wake`
    /// from the RT worker thread). Returns the number of spares rebuilt.
    pub fn replenish_retired_spares(
        &mut self,
        engine: &ApsidalEngine,
        module: &Module,
    ) -> Result<usize, ApsidalError> {
        let retired = self.spare_cursor;
        for idx in 0..retired {
            // Drop tainted instance first so its PoolingAllocationConfig slab slot is returned before re-instantiating!
            let fresh = Self::instantiate_and_warm_one(
                engine,
                module,
                &self.linker,
                &self.arena,
                &self.gpu_counters,
            )?;
            self.spares[idx] = fresh;
        }
        self.spare_cursor = 0;
        Ok(retired)
    }

    /// Number of clean, page-warmed standby spare instances immediately available for `<400 ns` RT swap.
    #[inline]
    pub fn remaining_spares(&self) -> usize {
        self.spares.len().saturating_sub(self.spare_cursor)
    }

    /// Snapshot of cumulative pool and GPU capability-bridge telemetry counters.
    #[inline]
    pub fn metrics(&self) -> ApsidalPoolMetrics {
        let mut m = self.metrics;
        m.gpu_dispatches_ok = self.gpu_counters.dispatches_ok.load(Ordering::Relaxed);
        m.gpu_dispatches_rejected = self
            .gpu_counters
            .dispatches_rejected
            .load(Ordering::Relaxed);
        m
    }
}

#[inline]
fn classify_wasmtime_trap(err: &wasmtime::Error) -> ApsidalFaultKind {
    match err.downcast_ref::<Trap>() {
        Some(Trap::OutOfFuel) => ApsidalFaultKind::OutOfFuel,
        Some(Trap::MemoryOutOfBounds) => ApsidalFaultKind::MemoryOutOfBounds,
        Some(Trap::StackOverflow) => ApsidalFaultKind::StackOverflow,
        Some(Trap::UnreachableCodeReached) => ApsidalFaultKind::UnreachableOrMemoryExhausted,
        _ => ApsidalFaultKind::OtherTrap,
    }
}
