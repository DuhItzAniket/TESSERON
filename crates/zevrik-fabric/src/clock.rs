//! Monotonic TAI-aligned nanosecond clock and 6-stage cross-engine provenance stamps.

#![forbid(unsafe_code)]

use std::sync::OnceLock;
use std::time::Instant;

static PROCESS_EPOCH: OnceLock<Instant> = OnceLock::new();

/// Initialize or read the process-wide monotonic nanosecond clock (`0` heap allocations).
#[inline]
pub fn tai_now_ns() -> u64 {
    let epoch = PROCESS_EPOCH.get_or_init(Instant::now);
    // `u64::MAX` nanoseconds is ~584.9 years; saturating cast is infallible in practice.
    let elapsed = epoch.elapsed().as_nanos();
    if elapsed > u128::from(u64::MAX) {
        u64::MAX
    } else {
        elapsed as u64
    }
}

/// Six-stage nanosecond provenance record tracking a slot/frame across all TESSERON engines.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CrossLayerProvenance {
    /// Arrival of fronthaul / E3 I/Q or user-plane PDU at `Zevrik`.
    pub t_ingress_ns: u64,
    /// Completion of `Kymara` GPU neural receiver & RBIR SINR write.
    pub t_kymara_done_ns: u64,
    /// Timestamp of latest `Kovara` 3D ISAC spatial/blockage state consumed.
    pub t_kovara_update_ns: u64,
    /// Completion of `Apsidal` AOT WebAssembly DU reflex grant.
    pub t_apsidal_grant_ns: u64,
    /// Completion of `Oktara` TBS-atomic pruning & QUIC tile pack.
    pub t_oktara_egress_ns: u64,
    /// Generation timestamp of active `Collima` digital-twin calibrated weights.
    pub t_collima_swap_ns: u64,
}

impl CrossLayerProvenance {
    /// Latency spent in `Kymara` Class-A inline neural PHY (`ns`).
    #[inline]
    pub const fn kymara_latency_ns(&self) -> u64 {
        self.t_kymara_done_ns.saturating_sub(self.t_ingress_ns)
    }

    /// Latency spent in `Apsidal` Class-B Wasm DU reflex dApp (`ns`).
    #[inline]
    pub const fn apsidal_latency_ns(&self) -> u64 {
        self.t_apsidal_grant_ns
            .saturating_sub(self.t_kymara_done_ns)
    }

    /// Latency spent in `Oktara` Class-D semantic pruning & tiling (`ns`).
    #[inline]
    pub const fn oktara_latency_ns(&self) -> u64 {
        self.t_oktara_egress_ns
            .saturating_sub(self.t_apsidal_grant_ns)
    }

    /// Total synchronous critical-path duration from RF/PDU ingress to `Oktara` egress (`ns`).
    #[inline]
    pub const fn critical_path_ns(&self) -> u64 {
        self.t_oktara_egress_ns.saturating_sub(self.t_ingress_ns)
    }
}
