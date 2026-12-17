//! # `oktara-upf` — Class-D 6G Semantic User Plane Function & MTU-Tiled QUIC RFC 9221 Router
//!
//! `100%` `#![forbid(unsafe_code)]` crate evolving `PithRoute` into **TESSERON**'s Class-D Semantic UPF:
//! - **Predictive TBS-Atomic Hybrid Pruning ([`pruner`])**: Reads live cross-layer telemetry wait-free
//!   from [`zevrik_fabric::ZevrikStateTable`] + [`zevrik_fabric::ApsidalReflexGrant`], automatically
//!   switching across `< 12 dB` L2 Magnitude (`128 KiB` FP16 LUT), `>= 12 dB` zero-scan first-order
//!   Taylor sensitivity, and proactive 3D Fresnel pre-blockage joint Pareto pruning while guaranteeing
//!   exact byte compliance `total_wire_bytes <= tbs_budget_bytes`.
//! - **Per-Task Taylor & BatchNorm Mean-Shift Registry ([`registry`])**: Stores pre-sorted Taylor
//!   importance orders and unbiased BatchNorm channel expectations $\mu_{\text{BN},c}$ for
//!   `Split-ResNet-18`, `Split-ViT-Tiny`, and `Split-YOLOv8n`.
//! - **MTU-Safe Sub-Tensor Channel Tiling & TMR-FEC Reconstruction ([`tiler`])**: Slices `32–64 KiB`
//!   sparse tensors into self-contained `<= 1,280–1,350 B` [`zevrik_fabric::OktaraTileHeader`]
//!   datagrams with Rate-1/3 Triple-Modular-Redundancy (TMR) + CRC-16 protected bitmasks and zero-alloc
//!   hardware `POPCNT` reconstruction.
//! - **Strict `1,400 B` PMTU TLS 1.3 QUIC RFC 9221 Router ([`quic`])**: Streams tiles over real
//!   `quinn` QUIC unreliable datagrams (`0` fragmentation, `0` Head-of-Line blocking under 15%+ random
//!   tile loss, `0` `POPCNT` desynchronization).

#![forbid(unsafe_code)]

pub mod fp16;
pub mod int8_rd;
pub mod n3_gtpu_pfcp;
pub mod pruner;
pub mod quic;
pub mod registry;
pub mod tiler;

pub use fp16::{
    channel_l2_energy_fp16, channel_l2_energy_fp32, f16_bits_to_f32, f32_to_f16_bits, warm_fp16_lut,
};
pub use int8_rd::{
    encode_int8_rd_payload, quantize_channel_fp16_to_int8, reconstruct_int8_to_f16_tolerant,
    solve_lagrangian_rd_int8, LagrangianRdDecision, SemanticWireQuant,
    TolerantInt8ReconstructReport,
};
pub use n3_gtpu_pfcp::{
    encode_gtpu_qfi_pdu, parse_gtpu_qfi_pdu, GtpuHeaderView, PfcpForwardAction,
    PfcpForwardingTable, PfcpMatchDecision, PfcpPdrRule, PfcpQerProfile,
    GTPU_EXT_PDU_SESSION_CONTAINER, GTPU_MSG_TYPE_GPDU, GTPU_QFI_HEADER_LEN,
};
pub use pruner::{
    plan_tbs_atomic_pruning, OktaraPrunePlan, OktaraPruningRegime, TensorDtype, TensorShape,
};
pub use quic::{
    OktaraHoLFreeAssembler, OktaraLinkImpairment, OktaraQuicMetrics, OktaraQuicMetricsSnapshot,
    OktaraQuicPair, ReconstructedQuicFrame, DEFAULT_5G_N3_LINK_MTU, DEFAULT_MAX_INFLIGHT_FRAMES,
};
pub use registry::{
    OktaraTaskRegistry, TaskSemanticProfile, MAX_REGISTERED_TASKS, MAX_TENSOR_CHANNELS,
    TASK_SPLIT_RESNET18, TASK_SPLIT_VIT_TINY, TASK_SPLIT_YOLOV8N,
};
pub use tiler::{
    prune_and_tile_from_zevrik_arena, prune_and_tile_tensor, reconstruct_tensor_from_tiles,
    OktaraError, OktaraScratchWorkspace, ReconstructReport, TiledFrameSummary, MAX_TILES_PER_FRAME,
    OKTARA_QUIC_1400_SAFE_TILE_BYTES, TILE_FLAG_BN_COMPENSATED, TILE_FLAG_ERASURE_PARITY,
    TILE_FLAG_PRE_BLOCKAGE,
};
