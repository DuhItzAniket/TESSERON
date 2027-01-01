# Ferricage — Documentation Bundle for TESSERON

> **Source Repository:** [`DuhItzAniket/Ferricage`](https://github.com/DuhItzAniket/Ferricage) (Release `v1.1.0-sionna-gpu`, Commit `f3ae29a`)  
> **Role in the 6G Rust Stack:** Deterministic, memory-safe **WebAssembly (Wasmtime AOT) AI dApp Sandbox** executing inside the **6G O-RAN Distributed Unit (DU)** at sub-millisecond Transmission Time Intervals (`0.5 ms` / `1.0 ms` TTI).

---

## Executive Summary

**Ferricage** solves the real-time isolation problem inside 6G O-RAN Distributed Units:
- Containerized Near-RT RIC xApps (`Docker` + network RPC) suffer `~1.92 s` cold-start, `~8.4 MiB` RSS/tenant, and `704 µs` P99 latency (violating a `500 µs` 6G TTI).
- Native C/C++ in-process plugins run in `< 0.5 µs` but provide zero memory safety or preemption—a single rogue bug crashes the entire base station.
- **Ferricage** compiles `#![no_std]` quantized INT8 neural radio-control policies (Link Adaptation / MCS selection and mmWave 64-beam predictive tracking) to **Ahead-of-Time (AOT) WebAssembly (`39 KiB` `.cwasm`)** and executes them via a pre-instantiated, **zero-allocation**, **lock-free** Rust host runtime aligned with **NVIDIA AI Aerial (`cuPHY` / `cuMAC` / `E3`)** and trained on **1.6M NVIDIA L4 GPU Sionna 3GPP TR 38.901** UE-slots.

### Key Measured Guarantees
| Metric | Verified Result | Reference |
| :--- | :--- | :--- |
| **Control-Loop Latency (100k TTIs, Fuel)** | `P50 = 0.764 µs`, `P99 = 0.833 µs`, `P99.9 = 6.679 µs`, `Max = 181.2 µs` | `0 / 100,000` deadline misses |
| **Speedup vs. Live Docker xApp** | **845× faster P99**, **15,192× faster cold-start**, **102× lower jitter**, **67.3× less memory** | `BENCHMARKS_AND_KPIS.md` |
| **Hot-Path Heap Allocations** | **0 allocations** across 10,000 consecutive TTIs | Runtime `CountingAllocator` proof |
| **Fault Containment (199 Rogue Faults)** | **199 / 199 (100%)** contained, **0 dropped adjacent slots**, `13.24 µs` P50 / `49.18 µs` P99 recovery | InfiniteLoop, OOB, MemoryExhaustion |
| **Multi-Tenant Density** | **100 concurrent isolated UEs** in `12.8 MiB` total linear memory (`128 KiB/UE`), `15.3 µs/dApp` cold-start | `ferricage-bench` |
| **Multi-Cell Parallel Throughput** | **508,112 TTIs/sec** across 2 pinned DU cells (`>250×` real-time for two 500 µs cells) | `abi_and_multicell.rs` |
| **Wireless KPIs (1.6M NVIDIA L4 Sionna Slots)** | `97.97%–101.00%` FP32 goodput parity; up to `+14.1%` over 3GPP CQI+OLLA at 28 GHz high-Doppler | `SIONNA_AND_TRAINING.md` |

---

## Documentation Index

| Document | Contents |
| :--- | :--- |
| **[`ARCHITECTURE.md`](ARCHITECTURE.md)** | System planes, crate dependency graph, threading/memory topology, lock-free `rtrb` pipeline, AOT pooling, and NVIDIA AI Aerial alignment. |
| **[`ABI_AND_CONTRACTS.md`](ABI_AND_CONTRACTS.md)** | Exact byte-level `#[repr(C)]` layouts (`TraceHeader` 32 B, `SlotTelemetry` 64 B, `LinkAdaptationAction` 32 B), Wasm linear-memory `SharedMailbox`, guest exports, `FaultMode` codes, and `ferricage_wasi_nn` hostcall ABI. |
| **[`CRATE_API_REFERENCE.md`](CRATE_API_REFERENCE.md)** | Public Rust structs, functions, CLI binaries, Cargo workspace dependencies, and `wasm32-unknown-unknown` compiler/linker flags. |
| **[`INVARIANTS_AND_VERIFICATION.md`](INVARIANTS_AND_VERIFICATION.md)** | Strict real-time systems invariants, `CountingAllocator` zero-alloc proof, Fuel-vs.-Epoch preemption ablation, 3-class fault-injection protocol, and GitHub Actions CI checks. |
| **[`BENCHMARKS_AND_KPIS.md`](BENCHMARKS_AND_KPIS.md)** | Full 5-baseline comparison (C++20, Rust, Python IPC, TCP/JSON xApp, Live Docker), 1–100 UE scaling, ABI ablation, 2-cell sharding, 1.6M-slot Sionna GPU KPIs, and links to raw CSVs/SVGs in `data/`. |
| **[`SIONNA_AND_TRAINING.md`](SIONNA_AND_TRAINING.md)** | Offline NVIDIA Sionna 1.x GPU channel trace pipeline, Q7 INT8 asymmetric BLER-safe MLP trainer, Google Drive dataset IDs, and Colab+ notebook workflow. |
| **[`INTEGRATION_SURFACE.md`](INTEGRATION_SURFACE.md)** | Concrete wireframing blueprint for connecting **Ferricage** with **BorrowPHY** (L1 TensorRT neural RX), **GlintSDF** (ISAC sensing DSP), and **PithRoute** (6G Semantic UPF / edge router) inside **TESSERON**. |
| **[`data/`](data/)** | Raw benchmark CSVs (`ferricage_eval_results.csv`, `fault_isolation_timeline.csv`, `kpi_sionna_*.csv`) and vector SVG plots (`fig1`–`fig4`). |
