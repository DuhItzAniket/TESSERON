# BorrowPHY — Reference Documentation Pack (for TESSERON)

> **Source Repository**: [`DuhItzAniket/BorrowPHY`](https://github.com/DuhItzAniket/BorrowPHY) (Release `v2.0.0-camera-ready`)  
> **Stack Role**: **Layer-1 (PHY) Memory-Safe, Zero-Copy Neural Receiver Runtime** (Rust 2021 + CUDA 12+ + TensorRT 10/11 `enqueueV3` + NVIDIA Sionna)

---

## 1. What BorrowPHY Is

**BorrowPHY** is a zero-allocation, zero-copy Rust physical-layer (L1) runtime that executes **NVIDIA Sionna-trained 5G/6G PUSCH neural receivers** on NVIDIA GPUs via **TensorRT 10/11 (`enqueueV3`)**, while eliminating asynchronous CPU–GPU DMA races, premature LLR reads, double-stream submissions, and buffer/engine use-after-free bugs **at compile time** through Rust's affine typestate system.

### Key Engineering Properties
- **Zero external Rust crate dependencies** (`Cargo.toml` uses only `std` + `core`) — embeds cleanly into any larger Rust Cargo workspace (`TESSERON`) without dependency conflicts.
- **Dual execution backends via Cargo feature flags**:
  - `--features mock-gpu` *(default)*: Runs the entire typestate pool, lock-free SPSC ring, schema validator, and multi-stream pipeline on CPU-only machines/CI without CUDA/TensorRT installed.
  - `--features cuda-trt`: Links real CUDA Runtime (`libcudart`) and TensorRT 10/11 (`libnvinfer`) via a 140-LOC C++17 C-ABI shim.
- **Minimal Audited `unsafe` TCB**: Only **128 lines of `unsafe` Rust (`4.40%` of 2,906 LOC)** strictly isolated inside private `ffi.rs` modules; the multi-stream orchestrator crate (`borrow-phy-core`) enforces `#![forbid(unsafe_code)]`.
- **Native Half-Bandwidth FP16 & TF32/FP32 DMA**: Supports both 4-byte `f32` and 2-byte IEEE 754 `F16` (`SampleDtype::F16`) page-locked pinned host memory directly bound to strongly-typed TensorRT 11 FP16 engines (`--stronglyTyped`).
- **Proven Sub-250 µs Real-Time 5G NR $\mu=2$ Compliance**: On NVIDIA A100, a BatchNorm-folded FP16 3GPP CDL-C DeepRx engine sustains **4,000.65 slots/s** (open-loop paced at `250 µs`) with **`P50 = 128.1 µs`**, **`Max = 183.5 µs < 250 µs`**, **`0.000%` deadline misses**, and **`0.000%` frame drops**.

---

## 2. Documentation Index (Inside `BorrowPHY/`)

| Document | Purpose for TESSERON Architecture & Wireframing |
|---|---|
| **[ARCHITECTURE.md](ARCHITECTURE.md)** | 4-crate workspace graph, typestate FSM (`PinnedSlot` → `InFlightSlot` → `CompletedSlot`), lock-free `SpscIndexRing`, TensorRT C-ABI shim, formal compile-time safety guarantees, and `unsafe` TCB audit. |
| **[API_AND_CONTRACTS.md](API_AND_CONTRACTS.md)** | Exact Rust public types & method signatures (`zeph-iq`, `clasp-rx`, `borrow-phy-core`), 5G NR OFDM grid profiles (`compact` / `51rb` / `273rb`), tensor I/O schemas, ONNX/TensorRT 11 `--stronglyTyped` export contract, and CLI flags. |
| **[INTEGRATION_BLUEPRINT.md](INTEGRATION_BLUEPRINT.md)** | Wireframing guide for combining **BorrowPHY (L1 PHY)** with **Ferricage (O-RAN DU Wasm dApps)**, **GlintSDF (ISAC Sensing)**, and **PithRoute (Semantic 6G UPF/Routing)** — exact data planes, telemetry hooks, shared pinned memory, and real-hardware constraints/gotchas. |
| **[BENCHMARKS_AND_EVALUATION.md](BENCHMARKS_AND_EVALUATION.md)** | Verified NVIDIA A100 + TensorRT 11.5 latency/throughput envelopes, Nsight Systems DMA/kernel breakdown, 5G NR $\mu=1$/$\mu=2$ open-loop results, 3GPP CDL-C (30 m/s) + LDPC coded BLER waterfall, and C++17 ASan/TSan safety comparison. |
| **[assets/](assets/)** | Embedded SVG charts (`three_way_speedup.svg`, `latency_p50_p999.svg`, `fp16_vs_tf32_speedup.svg`, `cdlc_ldpc_bler.svg`) and machine-readable benchmark CSVs / Nsight logs. |

---

## 3. Quick Build & Verification Cheatsheet

```bash
# Clone upstream BorrowPHY
git clone https://github.com/DuhItzAniket/BorrowPHY.git
cd BorrowPHY

# 1. CPU-only verification (default --features mock-gpu, zero external crates)
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
python3 scripts/audit_unsafe.py

# 2. Real NVIDIA GPU build (CUDA 12+ & TensorRT 10/11)
export CUDA_PATH=/usr/local/cuda
export TENSORRT_INC_DIR=/usr/include/x86_64-linux-gnu
export TENSORRT_LIB_DIR=/usr/lib/x86_64-linux-gnu
cargo build --release --no-default-features --features cuda-trt

# 3. Run real-time open-loop 5G NR mu=2 (250 us) FP16 benchmark
./target/release/borrow-phy-bench \
  --streams 3 --slots 3000 --numerology 2 --profile compact --dtype f16 \
  --open-loop-us 250 \
  --engine sionna_model/artifacts_cdlc/cdlc_rx_fp16.engine
```

---

## 4. Upstream Repository Map

```text
BorrowPHY/
├── Cargo.toml                     # Workspace root (Edition 2021, MSRV 1.75, zero external crates)
├── crates/
│   ├── zeph-iq/                   # Zero-copy pinned/device SlotPool, SpscIndexRing, typestate DMA
│   ├── clasp-rx/                  # RAII TensorRT 10/11 C++17 shim, load-time schema check, enqueueV3
│   ├── borrow-phy-core/           # #![forbid(unsafe_code)] multi-stream pipeline + C++17 baseline
│   └── borrow-phy-bench/          # Exact-percentile latency/jitter/drop harness + optional NVTX
├── sionna_model/                  # Sionna 5G NR PUSCH ResNet-2D / DeepRx training, ONNX & CDL-C LDPC
├── scripts/                       # audit_unsafe.py, run_sanitizer_study.py, plot_paper_figures.py
├── notebooks/                     # Reproducible Google Colab+ A100 evaluation notebooks (v3 & v4)
└── docs/results/                  # All raw A100 CSVs, Nsight summaries, SVGs, and LaTeX tables
```
