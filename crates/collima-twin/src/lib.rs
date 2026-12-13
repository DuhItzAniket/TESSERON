//! # `collima-twin` — Asynchronous Sionna RT 2.2 Digital-Twin Calibrator & Zero-Drop RCU Hot-Swapper
//!
//! `100%` `#![forbid(unsafe_code)]` crate implementing **TESSERON**'s Phase 5 `Collima` engine:
//! - **Lock-Free Cross-Layer Residual Ingestion ([`residuals`])**: Collects pilotless 5G NR HARQ-IR
//!   soft-combining bit-error labels from `Kymara` (`arXiv:2603.09644`) and 3D RF-vs-ray-trace
//!   specular reflection residuals from `Kovara` (`TRACE`, `arXiv:2609.32923`) without blocking RT cores.
//! - **Differentiable 28 GHz Fresnel EM & Site-Specific Beam/NRX Calibrator ([`em_calibrator`])**:
//!   Solves damped Gauss-Newton updates over urban surface $(\varepsilon_r, \sigma, \Delta\phi)$,
//!   aligns the 64-beam NLoS specular bypass codebook offset, and calibrates site-specific `Kymara`
//!   `NlosDeepRx` plans—cutting 28 GHz NLoS blockage coded slot BLER by `> 70%` (`> 50%` target).
//! - **Zero-Drop Multi-Generation RCU Hot-Swapper ([`rcu`])**: Atomically flips coherent
//!   `(KymaraEngineBank, wasmtime::Module)` bundles mid-traffic with **`0` dropped slots across
//!   100,000+ open-loop TTIs** and **`0` heap allocations** on the real-time reader thread.

#![forbid(unsafe_code)]

pub mod em_calibrator;
pub mod rcu;
pub mod residuals;

pub use em_calibrator::{
    fresnel_te_reflection_28ghz, CalibrationEpochReport, CollimaDtilCalibrator, EmMaterialParams,
    CARRIER_FREQ_28GHZ_HZ, EPSILON_0_F_PER_M,
};
pub use rcu::{
    CollimaHotSwapManager, CollimaRcuBank, CollimaRcuError, CollimaTwinBundle,
    DEFAULT_RCU_RING_SLOTS,
};
pub use residuals::{
    CollimaResidualCollector, HarqResidualSample, SpatialPathResidualSample, TwinMaterialId,
};
