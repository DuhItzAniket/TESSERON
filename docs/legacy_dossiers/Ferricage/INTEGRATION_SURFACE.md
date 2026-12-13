# Ferricage — TESSERON Integration Surface & Wireframing Blueprint

This document defines the exact boundaries, shared binary contracts, ring-buffer handoffs, and hostcall interfaces so the **TESSERON** architecture session can wireframe **Ferricage** cleanly with its three sibling 6G Rust repositories:

- **BorrowPHY** (`DuhItzAniket/BorrowPHY`) — L1 Neural Receiver Runtime (Rust + TensorRT 10, zero-copy GPU/host buffer lifetime guarantees)
- **Ferricage** (`DuhItzAniket/Ferricage`) — L1/L2 Real-Time Wasm AI dApp Sandbox inside the 6G DU (`MarrowWasm` + `QuellDU`)
- **GlintSDF** (`DuhItzAniket/GlintSDF`) — Lock-Free 6G ISAC Sensing Data Function (Zero-Alloc Range-Doppler DSP + ONNX Runtime + Sionna RT)
- **PithRoute** (`DuhItzAniket/PithRoute`) — 6G Semantic-Aware UPF & Channel-Adaptive Edge Routing Engine

---

## 1. Where Ferricage Sits in the 4-Pillar TESSERON Stack

```mermaid
flowchart LR
    subgraph L1["L1 Baseband & Sensing Plane (<= 500 us TTI)"]
        BP["BorrowPHY\n(L1 Neural RX / TensorRT 10)\nProduces SINR, CQI, HARQ, RI"]
        GS["GlintSDF\n(ISAC Sensing Data Function)\nProduces Range, Velocity/Doppler,\nBeam/Target Angle"]
    end

    subgraph DU["L1/L2 DU Control Plane — FERRICAGE (< 1 us P99)"]
        ING["Wait-Free rtrb Ingress\nSlotTelemetry (64 B)"]
        QD["QuellDU RT Scheduler\n& Fault Watchdog"]
        MW["MarrowWasm AOT Pool\n- Link Adaptation MLP (MCS)\n- mmWave 64-Beam Tracker\n- wasi_nn_hook -> TensorRT"]
        ING --> QD <--> MW
    end

    subgraph UPF["L3 / Core Edge Plane"]
        PR["PithRoute\n(Semantic UPF & Channel-Adaptive\nEdge Router)"]
    end

    BP -->|"SINR, CQI, HARQ ACK/NACK, BLER"| ING
    GS -->|"Doppler (Hz), Target Beam Hint"| ING
    MW -.->|"Optional wasi_nn_hook\nGPU tensor offload"| BP
    QD -->|"LinkAdaptationAction (32 B):\nMCS, Beam, TxPower -> PHY/MAC"| BP
    QD -->|"Spectral Efficiency, Expected BLER,\nPRB Load, Safe-Mode Status"| PR
    PR -->|"Slice Priority / Buffer Occupancy\n(buffer_occupancy_kb, flags)"| ING
```

---

## 2. Exact Integration Ports Provided by Ferricage

### Port A: Ingress from **BorrowPHY** & **GlintSDF** → **Ferricage** (`SlotTelemetry`, 64 B)
- **Transport:** Lock-free `rtrb::Producer<SlotTelemetry>` (or shared memory ring buffer carrying 64 B cache-aligned `#[repr(C)]` frames).
- **From BorrowPHY (L1 Neural RX):** Populate `slot_id`, `ue_id`, `cell_id`, `sinr_db`, `sinr_avg_db`, `cqi`, `harq_ack`, `ri`, `bler_ewma`, `timestamp_ns`.
- **From GlintSDF (ISAC Sensing):** Populate `doppler_hz` (directly from Range-Doppler velocity estimation, normalized `[0..4000 Hz]`) and `prev_beam_idx` / target angle hint.
- **Reserved Extension Bytes Already Available Without Breaking ABI Size (64 B):**
  - `SlotTelemetry::_reserved: [u8; 2]` (offset `46..48`) — e.g., ISAC target-detected flag / slice QoS class
  - `SlotTelemetry::_pad: [u8; 8]` (offset `56..64`) — e.g., `range_m: f32` + `velocity_mps: f32` from GlintSDF, or semantic flow ID from PithRoute!

### Port B: Actuation from **Ferricage** → **BorrowPHY** & **PithRoute** (`LinkAdaptationAction`, 32 B)
- **To BorrowPHY / cuMAC:** `mcs_index` (`0..=28`), `beam_index` (`0..=63`), `tx_power_offset_db` (`-3..+3 dB`), `status_flags` (`STATUS_VALID` | `STATUS_FALLBACK_SAFE_MODE`).
- **To PithRoute (Channel-Adaptive Semantic UPF):** Stream `spectral_efficiency` (bps/Hz), `expected_bler`, `mcs_index`, and `STATUS_FALLBACK_SAFE_MODE` over an `rtrb` egress queue so **PithRoute** can dynamically adapt semantic compression ratios, FEC redundancy, or edge path selection when a UE's radio link degrades or enters safe-mode fallback.
- **Reserved Extension Bytes Available Without Breaking ABI Size (32 B):**
  - `LinkAdaptationAction::_reserved: u32` (offset `28..32`) — e.g., recommended semantic bitrate / QoS tier hint for PithRoute.

### Port C: GPU Offload Hostcall from **Ferricage** → **BorrowPHY** (`wasi_nn_hook.rs`)
- `marrow_wasm::register_wasi_nn_hostcall` exposes `ferricage_wasi_nn::infer_tensor(in_ptr, in_len, out_ptr, out_len) -> i32`.
- In **TESSERON**, the closure inside `wasi_nn_hook.rs` is the exact seam where a Wasm dApp can trigger a **BorrowPHY** TensorRT 10 zero-copy inference pass while retaining Wasmtime's linear-memory bounds validation (`in_end <= mem_size && out_end <= mem_size`) and zero-alloc guarantees.

### Port D: Unified Offline Channel Datasets (Shared NVIDIA Sionna 1.x Traces)
- All 4 repos use **NVIDIA Sionna**. Ferricage's packed binary trace format (`TraceHeader` 32 B + `SlotTelemetry` 64 B, magic `b"FERRICAG"`) and Google Drive datasets (`sionna_cdl_a_fr1_50k.bin`, `sionna_cdl_c_fr2_100k.bin`, `sionna_tdl_a_highdoppler_50k.bin`) can serve as a shared deterministic replay timeline across BorrowPHY, Ferricage, GlintSDF, and PithRoute.

---

## 3. Recommended Crate Import Strategy in a Unified TESSERON Workspace

To embed Ferricage inside a unified `TESSERON` Cargo workspace without modifying Ferricage's core invariants:
1. Pull `ferricage-dapp-sdk`, `marrow-wasm`, and `quell-du` as workspace members or Git dependencies pinned to tag `v1.1.0-sionna-gpu`.
2. Keep `MarrowConfig::enable_fuel_metering = true` and `enable_epoch_interruption = false` on pinned RT DU cores (avoiding the `20 kHz` epoch-ticker jitter).
3. Pin each subsystem to disjoint CPU cores (`BorrowPHY` host driver on Core A, `QuellDU` on Core B, `GlintSDF` Range-Doppler DSP on Core C, `PithRoute` UPF on Core D) connected via `rtrb` SPSC ring buffers to preserve **zero mutexes** and **zero hot-path heap allocations** end-to-end across all four pillars.
