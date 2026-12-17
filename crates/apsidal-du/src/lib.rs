//! # `apsidal-du` — Class-B O-RAN DU Zero-Allocation Wasmtime AOT Reflex Sandbox
//!
//! Solves the **September 2026 OCUDU Class-B dApp Sandboxing Gap (`arXiv:2609.07805`)** while
//! closing both validity gaps of standalone `Ferricage`:
//! 1. **In-Process Cranelift AOT (`.cwasm`) + `wasm32::v128` SIMD128 Reflex Policy**: Executes
//!    joint PHY (`Kymara` profile & MCS) + 64-Beam + Semantic UPF (`Oktara` TBS budget & policy)
//!    control in `< 1 µs` inside bounded `256 KiB` linear memory (`PoolingAllocationConfig`) with
//!    deterministic `50,000`-instruction fuel preemption.
//! 2. **`< 200 ns` Zero-Allocation Standby Spare-Instance Swap**: Pre-instantiates and page-warms
//!    a ring of standby spare instances so rogue dApp traps (`OutOfFuel`, `MemoryOutOfBounds`,
//!    `MemoryExhaustion`) swap in a clean instance via `core::mem::swap` and emit a signed
//!    [`zevrik_fabric::ApsidalReflexGrant::safe_fallback`] without calling `Store::new` on the RT thread.
//! 3. **Zero-Copy `ZevrikSlotHandle` GPU Capability Hostcall (`apsidal_gpu::dispatch_kymara_slot`)**:
//!    Allows a `256 KiB` Wasm dApp to validate and steer `734 KiB` wideband 100 MHz `Kymara` I/Q
//!    slots directly inside [`zevrik_fabric::ZevrikArena`] without copying wideband samples.

pub mod engine;
pub mod pool;

pub use apsidal_sdk::{
    compute_fr2_tbs_bytes_nostd, extract_q7_features, infer_joint_reflex, ApsidalGrantOutbox,
    ApsidalTelemetryInbox, FaultInjectMode, APSIDAL_STATUS_GPU_HANDLE_DISPATCHED,
    APSIDAL_STATUS_PRE_BLOCKAGE_REFLEX, APSIDAL_STATUS_SAFE_FALLBACK, APSIDAL_STATUS_VALID,
};
pub use engine::{ApsidalEngine, ApsidalError, ApsidalSandboxConfig, EMBEDDED_REFLEX_DAPP_WASM};
pub use pool::{
    validate_guest_linear_slice, ApsidalFaultKind, ApsidalPoolMetrics, ApsidalSandboxPool,
    ApsidalTickOutcome, GpuCapabilityDispatch, WASI_NN_ERR_BOUNDS,
};
pub use wasmtime::Module as ApsidalModule;

use zevrik_fabric::{
    tai_now_ns, ZevrikSlotHandle, ZevrikStateTable, GRANT_STATUS_SAFE_FALLBACK,
    LINK_FLAG_SAFE_FALLBACK,
};

/// Reads live cross-layer telemetry for `session_id` from [`ZevrikStateTable`], executes one
/// `Apsidal` Class-B Wasm reflex tick on `slot_idx`, and atomically stamps the resulting actuation
/// grant (`active_mcs`, `active_beam`, `engine_profile`, `next_tbs_bytes`, `flags`) back into
/// [`ZevrikStateTable`] with **zero heap allocations**.
pub fn execute_du_reflex_over_zevrik(
    pool: &mut ApsidalSandboxPool,
    table: &ZevrikStateTable,
    slot_idx: usize,
    session_id: u64,
    cap_handle: Option<ZevrikSlotHandle>,
    n_prb_ul_bwp: u16,
) -> Result<ApsidalTickOutcome, ApsidalError> {
    let (state, _seq) = table
        .read_session(session_id)
        .map_err(ApsidalError::ZevrikSeqlock)?;

    let outcome = pool.invoke_reflex_slot(
        slot_idx,
        &state,
        cap_handle,
        FaultInjectMode::None,
        n_prb_ul_bwp,
    )?;

    let grant = outcome.grant;
    let now_ns = tai_now_ns();
    table
        .upsert_with(session_id, |prev| {
            let mut s = prev.unwrap_or(state);
            s.session_id = session_id;
            s.active_mcs = grant.mcs_index;
            s.active_beam = grant.beam_index;
            s.engine_profile = grant.kymara_engine_id;
            s.next_tbs_bytes = grant.granted_tbs_bytes;
            if (grant.status_flags & GRANT_STATUS_SAFE_FALLBACK) != 0 {
                s.flags |= LINK_FLAG_SAFE_FALLBACK;
            } else {
                s.flags &= !LINK_FLAG_SAFE_FALLBACK;
            }
            s.tai_timestamp_ns = now_ns;
            s
        })
        .map_err(ApsidalError::ZevrikSeqlock)?;

    Ok(outcome)
}
