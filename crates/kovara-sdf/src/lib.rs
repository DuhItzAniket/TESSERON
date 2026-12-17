//! # `kovara-sdf` — Class-C Wait-Free 3D Multi-Static ISAC & Fresnel Blockage Engine
//!
//! Evolves `GlintSDF` into **TESSERON**'s predictive spatial sensing engine (`100%`
//! `#![forbid(unsafe_code)]` crate-wide and `0` external crates.io dependencies):
//! - [`ingress_dsp::WaitFreeIsacSplitter`]: Wait-free SPSC comm fast-path carrying 16-byte
//!   [`zevrik_fabric::ZevrikSlotHandle`] capabilities (`0` 256-byte MTU ceiling, flat `< 1 µs`
//!   latency under `25×` sensing storms) paired with a lock-free drop-oldest CIR echo ring.
//! - [`ingress_dsp::NeuralMtiRangeDopplerDsp`]: Zero-allocation in-house Radix-2 2D Range-Doppler
//!   FFT with two-timescale `NeuralMTI` urban clutter & stationary multipath sidelobe suppression.
//! - [`cfar_classify::Cfar2dSubBinDetector`] & [`cfar_classify::DopplerNetV2`]: $O(1)$ 2D
//!   integral-image guard/training CA-CFAR multi-target detector (`<= 8` targets/cell) with 2D
//!   parabolic sub-bin interpolation and local `5x5` patch micro-classifier.
//! - [`fusion_3d::KovaraMultiTargetTracker`]: 12-iteration SNR-weighted damped 3D Gauss-Newton
//!   slant-range trilateration, 3D Doppler velocity LS, analytical 3D Cramér-Rao Lower Bound
//!   (`CRLB`), and 64-slot 3D Alpha-Beta kinematic tracking.
//! - [`fresnel_zevrik::predict_3d_fresnel_blockage`]: Continuous-time 3D First-Fresnel-Zone
//!   Time-to-Blockage ($\tau_{\text{TTA}}$) & $P_{\text{NLoS}}$ predictor writing lock-free into
//!   [`zevrik_fabric::ZevrikStateTable`].

#![forbid(unsafe_code)]

pub mod cfar_classify;
pub mod frames;
pub mod fresnel_zevrik;
pub mod fusion_3d;
pub mod ingress_dsp;

pub use cfar_classify::{
    CellObservationBatch, CellRadarObservation, Cfar2dConfig, Cfar2dSubBinDetector, DopplerNetV2,
    SensingClassifier, MAX_PEAKS_PER_CELL,
};
pub use frames::{
    CommFastFrame, Complex32, DelayDopplerMap, IsacRadioProfile, KovaraIngressFrame,
    SensingCirEcho, TargetClass, NUM_DOPPLER_BINS, NUM_RANGE_BINS, SPEED_OF_LIGHT_MPS,
};
pub use fresnel_zevrik::{
    itu_r_p526_knife_edge_loss_db, itu_r_p526_nu, itu_r_p526_oriented_box_diffraction_loss_db,
    normal_cdf_f32, predict_3d_fresnel_blockage, publish_kovara_spatial_to_zevrik,
    FresnelBlockageForecast,
};
pub use fusion_3d::{
    compute_3d_crlb_rmse_bound_m, compute_3d_fim_covariance_and_crlb,
    default_munich_4cell_3d_anchors, solve_3d_bistatic_doppler_velocity,
    solve_3d_bistatic_ellipsoidal_position, solve_3d_doppler_velocity,
    solve_3d_multistatic_position, FusedEpochBatch, FusedTarget3d, GnbAnchor3d, IsacTopologyMode,
    KovaraMultiTargetTracker, MAX_COOP_CELLS, MAX_SPATIAL_TRACKS, MAX_TARGETS_PER_EPOCH,
};
pub use ingress_dsp::{
    estimate_ofdm_pilots_to_cir, NeuralMtiRangeDopplerDsp, SplitterMetrics, WaitFreeIsacSplitter,
};
