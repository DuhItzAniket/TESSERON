# GlintSDF — Technical Handoff & Integration Dossier

> **Source Repository**: [`DuhItzAniket/GlintSDF`](https://github.com/DuhItzAniket/GlintSDF)  
> **Release / Commit**: `v0.2.0` (`main` @ `8f6912e`) — CI Passing  
> **Domain**: 6G Integrated Sensing and Communications (ISAC) — Lock-Free Rust Sensing Data Function (SDF)  
> **NVIDIA 6G Program Links**: `NVlabs/sionna` (Sionna RT / Mitsuba 3), `NVIDIA/aerial-framework`, `NVIDIA/aerial-cuda-accelerated-ran`

---

## 1. What GlintSDF Is

**GlintSDF** is a lock-free, zero-GC Rust **Sensing Data Function (SDF)** microservice that sits at the 6G RAN/edge boundary to:
1. **Ingest & Split** high-rate mixed 6G OFDM streams (live user-plane communication frames + monostatic/bistatic RF sensing pilot CIR echoes) without locks, mutex stalls, or heap allocations (**`cleave-sdf`**).
2. **Compute 2D Range-Doppler Heatmaps** with static urban building clutter cancellation and **zero heap allocations** inside the baseband DSP loop (`rustfft`).
3. **Run Real-Time Spatial AI & Multi-Cell Fusion** using a **19.4 KiB Range-Invariant ONNX model (`DopplerNet`)** via `ort` (or zero-dependency 2D CA-CFAR fallback), damped **2D Gauss-Newton range trilateration**, weighted least-squares **2D Doppler velocity reconstruction**, and a fixed-capacity lock-free spatial track table (**`weft-sdf`**).
4. **Expose Real-Time `SpatialAlert`s** with 4-stage nanosecond provenance timestamps over async **`axum` WebSockets/REST** (**`glint-exposure`**), zero-copy binary **UDP**, and a 3GPP-style **gRPC Protobuf** schema (`glint_sdf.proto`).

---

## 2. Document Index (For Cross-Repo Wireframing in `TESSERON`)

| Document | Purpose |
| :--- | :--- |
| **[ARCHITECTURE.md](ARCHITECTURE.md)** | System topology, Mermaid dataflow, threading model, memory layout, and strict lock-free / zero-alloc invariants. |
| **[INTERFACES_AND_ABI.md](INTERFACES_AND_ABI.md)** | Exact `#[repr(C)]` binary frame schemas, byte sizes, Rust traits (`SensingInferenceEngine`, `AlertSink`), binary trace format (`GLINTSDF`), REST/WS endpoints, and gRPC schema. |
| **[INTEGRATION_GUIDE.md](INTEGRATION_GUIDE.md)** | Concrete architectural touchpoints for wireframing/combining **GlintSDF** with **BorrowPHY**, **PithRoute**, and **Ferricage**. |
| **[BENCHMARKS_AND_ASSETS.md](BENCHMARKS_AND_ASSETS.md)** | Verified 3D NVIDIA Sionna RT Munich evaluation numbers (1–16 cells, 0.97 m 2D RMSE, 1.000 F1, 0.00 MiB RSS drift, 1×–25× comm isolation), ONNX model spec, and Google Drive asset IDs. |
| **[REPRODUCIBILITY_CLI.md](REPRODUCIBILITY_CLI.md)** | Exact commands to build, run all 10 proof tests, launch `glint-sdf-server`, generate 3D Sionna RT traces on Colab+, train ONNX, and reproduce all benchmarks. |
| **[proto/glint_sdf.proto](proto/glint_sdf.proto)** | 3GPP-style `SensingDataFunction` Protobuf v3 contract. |
| **[figures/](figures/)** | All 5 verified evaluation figures (`fig1`–`fig5`) generated on the 3D Sionna RT Munich dataset. |

---

## 3. At-a-Glance Verified Metrics (`v0.2.0`, 3D Sionna RT Munich 28 GHz / 400 MHz)

| Metric | GlintSDF Value | Comparison Baseline |
| :--- | :--- | :--- |
| **4-Cell E2E Latency (P50 / P99)** | **291.1 μs / 720.9 μs** (CFAR) · **432.6 μs / 1,366.0 μs** (Live ORT) | Go (GC): 556.5 / 1,011.2 μs · Python (ORT): 2,032.6 / 4,712.5 μs |
| **16-Cell E2E Latency (P50)** | **1,118.2 μs** (CFAR) · **1,186.8 μs** (Live ORT) | Python (ORT): **26,024.8 μs** (**21.9×–23.3× slower**) |
| **4-Cell Localization Accuracy** | **0.97 m 2D Pos RMSE** · **1.000 F1** | Single-cell unfused: 12.12 m RMSE (**12.5× worse**) |
| **DSP Hot-Loop Heap Allocations** | **0 allocations** across 50 CPIs (global-allocator test) | — |
| **15s Continuous RSS Drift (4 Cells)** | **0.00 MiB** (29.17 MiB flat, CFAR) · 0 GC cycles | Go: +10.56 MiB (6 GCs) · Python: 75.42 MiB (570 GCs) |
| **Live 6G Comm Latency (25× Sensing Spike)** | **0.9 μs P50** (0 comm drops, 37,468 stale echoes evicted) | Shared Mutex Queue: 3.3 μs P50 (3.3× degradation) |
| **ONNX Model Footprint & Accuracy** | **19.4 KiB** (`DopplerNet`, opset 18) · **96.35%** val acc | 1.000 Clutter F1 · 1.000 Pedestrian F1 |
