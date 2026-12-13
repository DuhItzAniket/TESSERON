//! # `tesseron-bench` — Unified 6-Engine Open-Loop HIL & 6-Way Knockout Ablation Suite
//!
//! `100%` `#![forbid(unsafe_code)]` benchmark harness integrating all six **TESSERON** engines
//! (`Zevrik`, `Kymara`, `Kovara`, `Apsidal`, `Oktara`, `Collima`) across:
//! 1. [`munich_hil`]: 400-slot (`200 ms`) 4-cell 28 GHz Munich street intersection with a `15 m/s`
//!    delivery truck occluding a mobile Physical-AI agent streaming both `Split-ResNet-18` (`32 KiB`)
//!    and `Split-ViT-Tiny` (`24 KiB`), plus the 6-row Leave-One-Out Knockout Ablation.
//! 2. [`aerial_ota`]: **NVIDIA Aerial Sense (`Aerial ISAC SDK 1.1`)** PUSCH/DMRS/SRS trace replay
//!    over `zevrik-e3` (`SharedMemoryHeader v1.1.0`, `/dev/shm/e3_ran_buffers`) into `Kovara` + `Apsidal`.

#![forbid(unsafe_code)]

pub mod aerial_ota;
pub mod munich_hil;

pub use aerial_ota::{run_aerial_e3_ota_replay, AerialOtaReplaySummary};
pub use munich_hil::{
    run_full_6way_knockout_ablation, run_munich_blockage_variant, AblationSummaryRow,
    AblationVariant, MunichSlotRecord,
};
