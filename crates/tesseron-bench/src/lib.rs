//! # `tesseron-bench` — Unified 6-Engine Surrogate-Free FR2 HIL & 50-Seed Monte Carlo Suite
//!
//! `100%` `#![forbid(unsafe_code)]` benchmark harness integrating all six **TESSERON** engines
//! (`Zevrik`, `Kymara`, `Kovara`, `Apsidal`, `Oktara`, `Collima`) across:
//! 1. [`munich_hil`]: `1,600`-slot (`400.0 ms`, `0.250 ms/slot` FR2 $\mu = 2$, `132 RB` = `100 MHz`
//!    1:1 coupled BWP, `100` discrete `4.0 ms` half-slot-SRS CPIs) 4-cell 28 GHz Munich street-canyon
//!    intersection with a `[5.2m × 2.3m × 3.4m]` delivery van occluding a mobile Physical-AI agent
//!    streaming `Split-ResNet-18` (`32 KiB`) and `Split-ViT-Tiny` (`24 KiB`) over real 3GPP TR 38.901
//!    `TDL-D`/`TDL-C` multipath, layered 5G QC-LDPC decoding, 10-class neural classification heads,
//!    FAPI P7 `G/D/1` slot-deadline queueing, $N = 50$ Monte Carlo seeds (95% Bootstrap CIs),
//!    velocity sweeps (`5..25 m/s`), and multi-UE scaling (`1..32 UEs`).
//! 2. [`aerial_ota`]: Multi-cell O-RAN E3 (`SharedMemoryHeader v1.1.0`) shared-memory conformance &
//!    `.e3trace` binary replay into 4 independent per-gNB `Kovara` DSP banks and `Apsidal` Wasm DU control.

#![forbid(unsafe_code)]

pub mod aerial_ota;
pub mod munich_hil;

pub use aerial_ota::{
    export_canonical_4cell_e3trace, run_aerial_e3_ota_replay, run_e3_shm_conformance_benchmark,
    run_e3trace_file_replay, AerialOtaReplaySummary,
};
pub use munich_hil::{
    l4_trt_fp16_profile_gpu_us, run_full_6way_knockout_ablation, run_monte_carlo_6way_ablation,
    run_multi_ue_scaling_sweep, run_munich_blockage_variant,
    run_munich_blockage_variant_with_config, run_velocity_sweep_ablation, AblationSummaryRow,
    AblationVariant, MetricCi95, MonteCarloAblationRow, MultiUeScalingRow, MunichSimConfig,
    MunichSlotRecord, VelocitySweepRow, FR2_MU2_100MHZ_PRBS, FR2_MU2_SLOT_MS, FR2_MU2_SLOT_US,
    FR2_UL_MIMO_LAYERS, PHYSICAL_AI_APP_DEADLINE_MS,
};
