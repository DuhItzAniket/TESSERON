//! # `zevrik-fabric`
//!
//! Zero-dependency, zero-allocation cross-layer shared-memory and capability fabric for **TESSERON**:
//! - [`clock`]: Monotonic TAI-aligned nanosecond clock and 6-stage provenance timestamps.
//! - [`seqlock`]: 64-byte cache-line-aligned multi-writer / wait-free-reader atomic seqlock table
//!   ([`seqlock::ZevrikStateTable`], [`seqlock::ZevrikLinkState`]) with open-addressing collision
//!   protection and optional cross-process POSIX `mmap` backing.
//! - [`arena`]: Lock-free zero-copy slab pool ([`arena::ZevrikArena`]) issuing temporal-safe
//!   16-byte [`arena::ZevrikSlotHandle`] capabilities across ring buffers and Wasm hostcalls.
//! - [`wireframes`]: Canonical 32-byte [`wireframes::ApsidalReflexGrant`] and 24-byte MTU-safe
//!   [`wireframes::OktaraTileHeader`] with Rate-1/3 Triple-Modular-Redundancy (TMR) bitmask FEC.

pub mod arena;
pub mod clock;
pub mod seqlock;
#[cfg(unix)]
pub mod shm;
mod sync;
pub mod wireframes;

pub use arena::{
    ArenaError, ArenaReadGuard, ArenaWriteLease, PayloadKind, ZevrikArena, ZevrikSlotHandle,
};
pub use clock::{tai_now_ns, CrossLayerProvenance};
pub use seqlock::{
    SeqlockError, ZevrikAtomicSlot, ZevrikLinkState, ZevrikStateTable, LINK_FLAG_HARQ_ACK,
    LINK_FLAG_NLOS_WARNING, LINK_FLAG_SAFE_FALLBACK, LINK_FLAG_TWIN_CALIBRATED, MAX_LINEAR_PROBES,
    TTA_CLEAR_LOS_MS,
};
pub use wireframes::{
    crc16_ccitt, decode_protected_tile_mask, encode_protected_tile_mask, ApsidalReflexGrant,
    OktaraTileHeader, WireError, GRANT_STATUS_PRE_BLOCKAGE_REFLEX, GRANT_STATUS_SAFE_FALLBACK,
    GRANT_STATUS_VALID, KYMARA_ENGINE_HIGH_DOPPLER_DEEPRX, KYMARA_ENGINE_LOS_SHALLOW,
    KYMARA_ENGINE_NLOS_DEEPRX, OKTARA_DEFAULT_QUIC_TILE_MTU, OKTARA_POLICY_L2_MAGNITUDE,
    OKTARA_POLICY_PRE_BLOCKAGE_AGGRESSIVE, OKTARA_POLICY_TAYLOR_SENSITIVITY,
};
