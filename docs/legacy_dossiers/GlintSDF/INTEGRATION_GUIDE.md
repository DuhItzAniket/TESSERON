# GlintSDF — Cross-Repo Integration & Wireframing Guide (`TESSERON`)

This guide explains how **GlintSDF** fits into a unified 6G AI-RAN + ISAC architecture alongside the sibling NVIDIA 6G Rust prototypes (**BorrowPHY**, **Ferricage**, and **PithRoute**).

---

## 1. Role in the Unified 6G Rust Stack

```mermaid
flowchart TB
    subgraph PHY["Layer 1 — Baseband PHY (BorrowPHY)"]
        BPHY["Zero-Copy OFDM / Channel Estimator<br/>(Demodulated Data + Raw 64-Tap CIRs)"]
    end

    subgraph DU["Layer 2 — Real-Time DU Control Sandbox (Ferricage)"]
        FERR["Wasmtime AOT dApp Sandbox (QuellDU / MarrowWasm)<br/>Sub-ms Beam Tracking & Link Adaptation (MCS)"]
    end

    subgraph SDF["ISAC Sensing Plane (GlintSDF)"]
        CLEAVE["CleaveSDF<br/>rtrb Comm Isolation + Zero-Alloc 2D FFT"]
        WEFT["WeftSDF<br/>DopplerNet ONNX + 2D Gauss-Newton Fusion"]
        EXP["glint-exposure<br/>WS / UDP / gRPC SpatialAlert Broker"]
        CLEAVE --> WEFT --> EXP
    end

    subgraph NET["Layer 3 / Core Routing & Semantic Control (PithRoute)"]
        PITH["Semantic-Aware / Spatial-Aware Routing &<br/>Multi-Cell Handoff / QoS Steering"]
    end

    BPHY -->|"RadioFrame #[repr(C)]<br/>(Comm + CIR Pilot Echoes)"| CLEAVE
    CLEAVE -->|"Wait-Free rtrb SPSC<br/>(Live User-Plane PDUs)"| PITH
    EXP -->|"SpatialAlert (pos, vel, class, track_id)<br/>Sub-ms UDP / Broadcast"| FERR
    EXP -->|"SpatialAlert (WS / gRPC / UDP)"| PITH
```

---

## 2. Concrete Wireframing Touchpoints

### A. `BorrowPHY` → `GlintSDF` (Upstream RF / Baseband Ingress)
- **Boundary**: `glint_proto::RadioFrame` (zero-copy `#[repr(C)]`).
- **How to connect**:
  - `BorrowPHY` extracts 64-tap complex baseband CIRs (`[Complex32; 64]`) from OFDM DMRS/sensing pilots and wraps user-plane transport blocks in `RadioFrame::new_comm(...)` and CIR taps in `RadioFrame::new_sensing(...)`.
  - Feed directly into `CellIngressHandle::splitter.ingest(frame)` (zero locks, zero heap allocations).
- **Guarantee**: Even if sensing processing spikes or downstream AI stalls, `BorrowPHY`'s live communication frames exit `CellIngressHandle::comm_rx` (`rtrb::Consumer<RadioFrame>`) with **0.9 μs median latency** and **0 drops**.

### B. `GlintSDF` → `Ferricage` (Sensing-Assisted Real-Time Beam / MCS dApps)
- **Boundary**: `glint_proto::SpatialAlert` (zero-copy `#[repr(C)]` via `ChannelAlertSink` or `UdpAlertSink`).
- **How to connect**:
  - `Ferricage` (`QuellDU` + `MarrowWasm`) executes sub-millisecond `wasm32` dApps for beam tracking and link adaptation (MCS selection) on 0.5 ms / 1 ms TTIs.
  - Because `GlintSDF` emits fused 2D target position `(pos_x_m, pos_y_m)`, 2D velocity vector `(vel_x_mps, vel_y_mps)`, and semantic `TargetClass` (`Pedestrian` / `Vehicle` / `Uav`) in **~291–432 μs**, `Ferricage` can feed `SpatialAlert` telemetry into its Wasm linear-memory ring buffer to **proactively steer mmWave beams** or anticipate impending blockage (e.g., vehicle/UAV entering LOS) *before* SNR drops!
- **Shared Crates**: Both repos already share `rtrb`, `hdrhistogram`, `quanta`-style monotonic timing, and `#[repr(C)]` zero-copy ABI conventions.

### C. `GlintSDF` → `PithRoute` (Spatial / Semantic-Aware Core Routing & Handover)
- **Boundary**: `glint-exposure` (`WS /v1/ws/alerts`, `GET /v1/telemetry`, or `proto/glint_sdf.proto` gRPC) + `CleaveSDF` `comm_rx`.
- **How to connect**:
  - `PithRoute` consumes live user-plane traffic from `CleaveSDF`'s `comm_rx` fast path while subscribing to `SpatialAlert` streams over `glint-exposure` (or in-process `ChannelAlertSink`).
  - Velocity vectors `(vel_x_mps, vel_y_mps)` and `contributing_cells_mask` allow `PithRoute` to trigger **proactive multi-cell handover / trajectory-aware route pre-warming** and prioritize safety-critical V2X/UAV control flows when a target enters a proximity threshold (`?max_range_m=10.0`).

---

## 3. Shared Workspace Merging Notes (If Unifying Under a Single Cargo Workspace)

If the `TESSERON` session combines all four repos into a unified monorepo or Cargo workspace:
1. **Dependency Alignment**: `GlintSDF` uses Rust Edition 2021, resolver `"2"`, `rtrb = "0.3"`, `crossbeam-channel = "0.5"`, `quanta = "0.12"`, `rustfft = "6.2"`, `hdrhistogram = "7.5"`, `ort = "2.0.0-rc.15"` (`load-dynamic`, no compile-time C++ download required), `tokio = "1"`, `axum = "0.8"`.
2. **Optional Dynamic ONNX Runtime**: Because `weft-sdf` uses `ort` with `load-dynamic`, the entire workspace compiles on any standard Rust toolchain without needing `libonnxruntime` at build time. At runtime, passing `--onnx-model <path>` + `ORT_DYLIB_PATH=<libonnxruntime.so>` activates live ONNX inference, while omitting it cleanly falls back to `CfarHeuristicEngine`.
3. **Zero-Alloc Test Isolation**: `crates/cleave-sdf/tests/zero_alloc_dsp.rs` defines a `#[global_allocator]` inside its own integration-test binary, so it will **not** conflict with any global allocator in sibling crates when merged into a larger workspace.
4. **Shared `#[repr(C)]` Clock**: To measure true cross-component latency across `BorrowPHY → GlintSDF → Ferricage → PithRoute` in a single process, share `glint_proto::now_ns()` (single `OnceLock<quanta::Clock>`) as the common monotonic nanosecond timebase.
