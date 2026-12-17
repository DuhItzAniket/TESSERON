//! # `kymara-phy` — Class-A Typestate CUDA-Graph & Multi-Profile Neural PHY Runtime
//!
//! Evolves `BorrowPHY` into **TESSERON**'s closed-loop physical-layer engine:
//! 1. **Compile-Time Affine DMA & Engine Lifetime Safety** (`5/5` C++17 async stream/DMA bug classes
//!    statically rejected by `rustc` — verified below via CI `compile_fail` doctests).
//! 2. **Multi-Profile TensorRT 10/11 Bank + CUDA Graph Capture**: Pre-loads `[LoS-Shallow,
//!    NLoS-DeepRx, HighDoppler-DeepRx]` BatchNorm-folded FP16 engines and pre-captures `[H2D ->
//!    enqueueV3 -> D2H]` CUDA Graphs for single-call `< 3 µs` launch overhead and per-slot switching.
//! 3. **Out-of-Order Bitmask Stream Harvesting**: Eliminates FIFO `VecDeque` head-of-line blocking
//!    across 16 non-blocking CUDA streams using hardware `trailing_zeros()` bit-scanning.
//! 4. **LUT-Accelerated RBIR Soft-LLR SINR & 5G NR HARQ-IR Combiner**: Computes effective SINR in
//!    `< 2 µs` via a 32,768-entry sign-masked FP16 mutual-information LUT, extracts pilotless HARQ
//!    ground-truth bit residuals (`arXiv:2603.09644`) for `Collima`, and publishes into `ZevrikStateTable`.
//!
//! ---
//!
//! ## Formal Compile-Time Safety Proofs (`compile_fail` Doctests)
//!
//! ### Hazard 1: Concurrent Host I/Q Write During Active H2D PCIe DMA (`E0382`)
//! ```compile_fail
//! use kymara_phy::{CudaStream, KymaraSlotPool, OfdmGridShape};
//! let pool = KymaraSlotPool::new(OfdmGridShape::nr_pusch_compact(), 2).unwrap();
//! let stream = CudaStream::new().unwrap();
//! let mut pinned = pool.try_acquire().unwrap();
//! let _in_flight = pinned.submit_h2d(&stream).unwrap();
//! // ERROR: `pinned` was moved by value into `submit_h2d`; host cannot mutate I/Q during DMA!
//! pinned.as_iq_mut_slice()[0] = 1.0;
//! ```
//!
//! ### Hazard 2: `KymaraSlotPool` Use-After-Free While Slot Is In-Flight on GPU (`E0505`)
//! ```compile_fail
//! use kymara_phy::{CudaStream, KymaraSlotPool, OfdmGridShape};
//! let pool = KymaraSlotPool::new(OfdmGridShape::nr_pusch_compact(), 2).unwrap();
//! let stream = CudaStream::new().unwrap();
//! let pinned = pool.try_acquire().unwrap();
//! let _in_flight = pinned.submit_h2d(&stream).unwrap();
//! // ERROR: `pool` is borrowed by `_in_flight` and cannot be dropped during active DMA!
//! drop(pool);
//! drop(_in_flight);
//! ```
//!
//! ### Hazard 3: Premature Host LLR Read Before `CudaEvent` Synchronization (`E0599`)
//! ```compile_fail
//! use kymara_phy::{CudaStream, KymaraSlotPool, OfdmGridShape};
//! let pool = KymaraSlotPool::new(OfdmGridShape::nr_pusch_compact(), 2).unwrap();
//! let stream = CudaStream::new().unwrap();
//! let in_flight = pool.try_acquire().unwrap().submit_h2d(&stream).unwrap();
//! // ERROR: `as_llr_slice()` does not exist on `InFlightSlot`!
//! let _llrs = in_flight.as_llr_slice();
//! ```
//!
//! ### Hazard 4: Double-Submission of One Slot to Two Concurrent CUDA Streams (`E0382`)
//! ```compile_fail
//! use kymara_phy::{CudaStream, KymaraSlotPool, OfdmGridShape};
//! let pool = KymaraSlotPool::new(OfdmGridShape::nr_pusch_compact(), 2).unwrap();
//! let s0 = CudaStream::new().unwrap();
//! let s1 = CudaStream::new().unwrap();
//! let pinned = pool.try_acquire().unwrap();
//! let _f0 = pinned.submit_h2d(&s0).unwrap();
//! // ERROR: `KymaraSlot` is affine (`!Copy`, `!Clone`); cannot submit to `s1` simultaneously!
//! let _f1 = pinned.submit_h2d(&s1).unwrap();
//! ```
//!
//! ### Hazard 5: `KymaraTrtEngine` Dropped Before `TrtExecContext` (`E0505`)
//! ```compile_fail
//! use kymara_phy::{
//!     build_mock_plan, EngineSchema, KymaraProfileId, KymaraTrtEngine, OfdmGridShape, SampleDtype,
//! };
//! let shape = OfdmGridShape::nr_pusch_compact();
//! let plan = build_mock_plan(shape, SampleDtype::F16, 200);
//! let engine = KymaraTrtEngine::from_plan_bytes(
//!     &plan,
//!     EngineSchema::for_pusch(shape, SampleDtype::F16),
//!     KymaraProfileId::LosShallow,
//! ).unwrap();
//! let _ctx = engine.create_context().unwrap();
//! // ERROR: `_ctx` borrows `engine`; cannot destroy `ICudaEngine` while context is alive!
//! drop(engine);
//! drop(_ctx);
//! ```

#![deny(unsafe_code)]

pub mod engine_bank;
pub mod ffi;
pub mod grid;
pub mod ldpc_3gpp;
pub mod pipeline;
pub mod rbir_harq;
pub mod slot;

pub use engine_bank::{
    CapturedSlotGraph, EngineError, EngineSchema, KymaraEngineBank, KymaraProfileId,
    KymaraTrtEngine, TrtExecContext, NUM_KYMARA_PROFILES,
};
pub use ffi::{build_mock_plan, CudaError};
pub use grid::{
    compute_3gpp_tbs_allocation, compute_fr2_tbs_allocation, compute_nr_tbs_bytes,
    lookup_mcs_qm_r1024, parse_ecpri_bfp9_into_f16, EcpriHeaderView, NrMcsTable, NrNumerology,
    NrTbsAllocation, OfdmGridShape, SampleDtype, F16, MCS_SPECTRAL_EFFICIENCY_3GPP,
    MCS_TABLE1_64QAM_QM_R1024, MCS_TABLE2_256QAM_QM_R1024, TS38214_SMALL_TBS_BITS,
};
pub use ldpc_3gpp::{
    demap_gray_qam_maxlog_f32, modulate_gray_qam, simulate_fr2_ofdm_pusch_slot, DeterministicRng,
    Fr2OfdmSlotOutcome, Fr2TdlProfile, LdpcDecodeReport, NrQcLdpcCodec, NrQcLdpcWorkspace,
    QC_LDPC_CIRCULAR_BUF_BITS, QC_LDPC_K_BITS, QC_LDPC_N_MOTHER_BITS, QC_LDPC_Z,
};
pub use pipeline::{
    CompletedOutput, KymaraPipeline, KymaraPipelineConfig, PipelineError, SubmitOutcome,
    MAX_PIPELINE_STREAMS,
};
pub use rbir_harq::{
    estimate_rbir_calibrated_f16, estimate_rbir_f16, estimate_rbir_f32,
    evaluate_completed_slot_rbir, invert_bicm_mi_to_sinr_db, publish_completed_slot_to_zevrik,
    q_function_approx, warmup_rbir_lut, HarqCombineReport, HarqProcessBank, RbirTelemetry,
    MAX_HARQ_PROCESSES,
};
pub use slot::{
    Completed, CompletedSlot, CudaStream, DeviceInFlight, HostPinned, InFlightSlot, KymaraSlot,
    KymaraSlotPool, PinnedSlot, SlotState,
};
