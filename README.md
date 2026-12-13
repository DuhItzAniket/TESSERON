<p align="center">
  <img src="assets/tesseron_banner.svg" alt="TESSERON — Sub-250 µs Spatial-to-Semantic 6G AI-RAN Stack in Memory-Safe Rust" width="100%"/>
</p>

<p align="center">
  <a href="https://github.com/DuhItzAniket/TESSERON/actions/workflows/ci.yml"><img src="https://github.com/DuhItzAniket/TESSERON/actions/workflows/ci.yml/badge.svg" alt="TESSERON Deterministic Rust CI"/></a>
  <img src="https://img.shields.io/badge/Rust-1.75%2B%20(2021)-000000?logo=rust&logoColor=white" alt="Rust 1.75+"/>
  <img src="https://img.shields.io/badge/NVIDIA%206G-AI%20Aerial%20%C2%B7%20Sionna%202.2.1-76B900?logo=nvidia&logoColor=white" alt="NVIDIA 6G Program"/>
  <img src="https://img.shields.io/badge/PHY-CUDA--Graph%20%C2%B7%20TensorRT%20FP16-00D4FF" alt="CUDA-Graph TensorRT FP16"/>
  <img src="https://img.shields.io/badge/DU%20Control-Wasmtime%2027%20AOT%20SIMD128-A855F7" alt="Wasmtime AOT SIMD128"/>
  <img src="https://img.shields.io/badge/Semantic%20UPF-QUIC%20RFC%209221-F59E0B" alt="QUIC RFC 9221"/>
  <img src="https://img.shields.io/badge/RT%20Hot--Path-0%20Heap%20Allocs-10B981" alt="0 Heap Allocations"/>
</p>

---

## Overview

**TESSERON** is a unified, memory-safe **6G AI-RAN research stack written in Rust** for the **NVIDIA 6G Developer Program** (`NVIDIA AI Aerial`, `NVIDIA Sionna 2.2.1`, `TensorRT FP16`, `Wasmtime 27 Cranelift AOT`, and `QUIC RFC 9221`).

At 28 GHz FR2/FR3 millimeter-wave frequencies ($\mu = 2$, **`250 µs` slot deadline**), a dynamic obstacle entering the first Fresnel zone induces a **`15–25 dB` LoS-to-NLoS diffraction drop within `1–3 ms`**. Conventional disaggregated RAN stacks suffer a **`54–88.5 ms` cascading outage** ("the NLoS Semantic Cliff"): static LoS physical-layer receivers collapse in coded BLER, out-of-process RIC/IPC control loops miss the `250 µs` slot deadline, and transport-blind User Plane Functions (UPFs) fragment multi-kilobyte split-DNN activation tensors across failing codeblocks where they stall behind reliable stream Head-of-Line (HoL) retransmissions.

**TESSERON** closes the entire **Spatial-to-Semantic loop (`Sense → Calibrate → Control → Decode → Route`) in `184.82 µs` P50**—comfortably inside a single `250 µs` $\mu=2$ slot—while enforcing compile-time affine DMA safety, zero real-time heap allocations, `< 200 ns` third-party WebAssembly fault containment, and zero-drop RCU neural weight hot-swapping.

> **Lineage:** TESSERON unifies and evolves four standalone systems prototypes—[`BorrowPHY`](docs/legacy_dossiers/BorrowPHY/README.md) (affine typestate Neural PHY), [`Ferricage`](docs/legacy_dossiers/Ferricage/README.md) (AOT WebAssembly DU sandbox), [`GlintSDF`](docs/legacy_dossiers/GlintSDF/README.md) (wait-free ISAC processing), and [`PithRoute`](docs/legacy_dossiers/PithRoute/README.md) (semantic tensor UPF)—closing every cross-layer boundary gap over a single lock-free shared-memory and capability-handle GPU substrate.

---

## Six-Engine Architecture

<p align="center">
  <img src="assets/tesseron_architecture.svg" alt="TESSERON Six-Engine Closed-Loop Architecture" width="100%"/>
</p>

| # | Engine | Workspace Crate(s) | Execution Class | Safety Boundary | Core Architectural Role |
| :-: | :--- | :--- | :--- | :--- | :--- |
| **1** | **`Zevrik`** | [`zevrik-fabric`](crates/zevrik-fabric)<br>[`zevrik-e3`](crates/zevrik-e3) | **Substrate**<br>(`< 50 ns` SHM) | Audited minimal `unsafe` | 64-byte cache-aligned odd/even atomic seqlock table (`ZevrikLinkState`), 64-bit generation-tagged zero-copy slab arena (`ZevrikArena`), TAI monotonic clock, and NVIDIA Aerial E3 (`SharedMemoryHeader v1.1.0`, `NVE3SHM1`) `/dev/shm` ring bridge. |
| **2** | **`Kymara`** | [`kymara-phy`](crates/kymara-phy) | **Class A**<br>(`164.46 µs` P50) | Affine typestates + `5` `compile_fail` doctests | Affine DMA pool (`HostPinned → DeviceInFlight → Completed`), multi-profile CUDA-Graph + TensorRT FP16 Neural Receiver (`LoS-Shallow` ↔ `NLoS-DeepRx` ↔ `HighDoppler-DeepRx`), 16-stream `u16` bitmask harvester, `128 KiB` `F16` RBIR SINR LUT, and 16-process HARQ-IR soft combiner. |
| **3** | **`Kovara`** | [`kovara-sdf`](crates/kovara-sdf) | **Class C**<br>(`0.28 µs` tap) | **`#![forbid(unsafe_code)]`** | Wait-free comm/ISAC splitter, zero-alloc Radix-2 2D Range-Doppler FFT + `NeuralMTI` clutter notch, $O(1)$ summed-area 2D CA-CFAR + parabolic sub-bin estimator, `DopplerNetV2`, 4-cell 3D damped Gauss-Newton + CRLB tracker, and 3D Fresnel Time-to-Blockage ($\tau_{\text{TTA}}$, $P_{\text{NLoS}}$) predictor. |
| **4** | **`Apsidal`** | [`apsidal-sdk`](crates/apsidal-sdk)<br>[`apsidal-du`](crates/apsidal-du) | **Class B**<br>(`0.85 µs` P50) | `#![no_std]` Wasm + pooling AOT host | Wasmtime 27 Cranelift `.cwasm` AOT DU sandbox, `wasm32::v128` (`i32x4_dot_i16x8`) joint grant policy, register-local fuel WCET enforcement, zero-copy `734 KiB` GPU capability hostcall, and **`174 ns` P50 zero-alloc standby spare-instance fault swap**. |
| **5** | **`Oktara`** | [`oktara-upf`](crates/oktara-upf) | **Class D**<br>(`19.25 µs` P50) | **`#![forbid(unsafe_code)]`** | Predictive TBS-atomic hybrid Taylor/L2/Pre-Blockage tensor pruner, per-task BatchNorm mean-shift compensator (**`54.23×` lower deep-fade MSE**), `24 B` `OktaraTileHeader` (`<= 1,280 B` tiles) with Rate-1/3 TMR-FEC bitmasks, and `1,400 B` PMTU TLS 1.3 `quinn` QUIC RFC 9221 datagram router. |
| **6** | **`Collima`** | [`collima-twin`](crates/collima-twin)<br>[`python/collima_rt`](python/collima_rt) | **Async DTIL**<br>(`0`-drop RCU) | **`#![forbid(unsafe_code)]`** | ITU-R P.2040-3 28 GHz Fresnel & NVIDIA Sionna `2.2.1` (`RCSSolver`) damped Gauss-Newton EM permittivity/conductivity + pilotless post-HARQ-IR calibrator (`0.8207 dB → 0.0067 dB` RMS residual) and multi-generation atomic RCU `.engine`/`.cwasm` hot-swapper (**`0 / 802,048` dropped slots**). |

Detailed binary ABI tables (`64 B` `ZevrikLinkState`, `32 B` `ApsidalReflexGrant`, `24 B` `OktaraTileHeader`) and concurrency proofs: **[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)**.

---

## Empirical Evaluation Summary (`--release` LTO)

### 1. Six-Way Leave-One-Out Knockout Ablation (4-Cell 28 GHz Munich Fresnel Truck Blockage)
Evaluated across `2,000` consecutive $\mu=2$ (`250 µs`) slots as a `15 m/s` delivery vehicle transits the first Fresnel zone (`-22 dB` LoS diffraction drop) while streaming dual split-inference workloads (**`Split-ResNet-18`** `[1, 256, 8, 8]` FP16 = `32 KiB` and **`Split-ViT-Tiny`** `[1, 192, 8, 8]` FP16 = `24 KiB`). Reference CSV: [`samples/sample_6way_ablation.csv`](samples/sample_6way_ablation.csv).

| Configuration | Sync Critical Path P50 / P99 | `250 µs` Hit Rate | 28 GHz NLoS Coded BLER | Semantic Outage | `Split-ResNet-18` NLoS Acc | `Split-ViT-Tiny` NLoS Acc | Frame Delivery P99 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full TESSERON (All 6 Engines)** | **`184.82 µs` / `270.48 µs`** | **`97.75%`** | **`1.31%`** | **`1.50 ms`** | **`91.94%`** | **`82.87%`** | **`0.44 ms`** |
| `w/o Kovara` *(Reactive CSI-Only)* | `171.54 µs` / `261.24 µs` | `98.00%` | `76.58%` | `54.00 ms` | `71.50%` | `42.00%` | `0.54 ms` |
| `w/o Kymara` *(Static LoS PHY)* | `184.76 µs` / `253.98 µs` | `99.00%` | `24.83%` | `69.00 ms` | `85.67%` | `63.52%` | `0.46 ms` |
| `w/o Apsidal` *(Out-of-Proc IPC / eBPF)* | `433.12 µs` / `518.84 µs` | **`0.00%`** | `0.05%` | `0.00 ms`* | `92.28%` | `83.26%` | `0.42 ms` |
| `w/o Oktara` *(Unpruned Reliable Stream)* | `165.50 µs` / `241.32 µs` | `99.50%` | `1.31%` | `88.50 ms` | `40.97%` | `38.77%` | **`95.00 ms`** |
| `w/o Collima` *(Uncalibrated EM Twin)* | `183.61 µs` / `218.00 µs` | `100.00%` | `6.29%` | `3.50 ms` | `88.59%` | `72.63%` | `0.51 ms` |

*\*Note: `w/o Apsidal` misses **100% (`0.00%` hit rate)** of `250 µs` $\mu=2$ real-time slot deadlines due to the `248.89 µs` out-of-process IPC control boundary.*

### 2. Synchronous Per-Slot Critical-Path Stage Breakdown (`Full TESSERON`)

| Pipeline Stage | Engine | P50 Latency | Share of `250 µs` ($\mu=2$) Slot Budget |
| :--- | :--- | :---: | :---: |
| Wait-Free Comm/ISAC Ingress Split | `Kovara` (`kovara-sdf`) | `0.28 µs` | `0.11%` |
| Multi-Profile FP16 Neural PHY + RBIR LUT + HARQ-IR | `Kymara` (`kymara-phy`) | `164.46 µs` | `65.78%` |
| AOT Wasm SIMD128 Reflex Grant + Seqlock Commit | `Apsidal` (`apsidal-du`) | `0.85 µs` | `0.34%` |
| TBS-Atomic Hybrid Prune + MTU Tile + TMR-FEC Mask | `Oktara` (`oktara-upf`) | `19.25 µs` | `7.70%` |
| **Total Synchronous Critical Path** | **All 4 Inline Stages** | **`184.82 µs`** | **`73.93%` (`+65.18 µs` headroom)** |

### 3. NVIDIA Aerial E3 `SharedMemoryHeader v1.1.0` OTA Replay & Microbenchmark Gates

| Verification Gate | Crate / Test Binary | Verified Result |
| :--- | :--- | :--- |
| **Aerial E3 `v1.1.0` 1,024-Frame (32-CPI) OTA Replay** | `crates/tesseron-bench/src/aerial_ota.rs` | **`5.06 µs` P50** ingest-to-grant, `0` ring overwrites, `32/32` moving targets tracked |
| **Compile-Time Affine DMA Safety** | `crates/kymara-phy/src/lib.rs` | **`5 / 5` `compile_fail` doctests** reject UAF, double-stream, and premature LLR reads |
| **1M Concurrent Seqlock Stress** | `crates/zevrik-fabric/tests/seqlock_and_wireframes.rs` | **`0` torn reads** across `1,000,000` concurrent PHY + ISAC partial updates |
| **Adversarial Wasm Fault Storm (`200` Traps / `10k` TTIs)** | `crates/apsidal-du/tests/rogue_fault_storm_containment.rs` | **`200 / 200` contained**, **`174 ns` P50** spare-instance swap, `0` clean-TTI allocs |
| **QUIC `1,400 B` PMTU + `14.8%` Loss + Bit-Flip Stress** | `crates/oktara-upf/tests/quic_mtu_15pct_loss_and_bn.rs` | **`100 / 100` frames assembled**, `0` HoL stalls, `0` `POPCNT` errors, **`54.23×` lower MSE** |
| **Mid-Traffic RCU `.engine` + `.cwasm` Hot-Swap** | `crates/collima-twin/tests/rcu_100k_zero_drop_and_dtil_bler.rs` | **`0 / 802,048` dropped slots** across `8` live generations; `0.8207 → 0.0067 dB` EM RMS |
| **Thread-Isolated `CountingAllocator` Hot-Path Proofs** | `8` workspace `zero_alloc_hotpath` integration binaries | **`0` heap allocations** across `Zevrik`, `zevrik-e3`, `Kymara`, `Kovara`, `Apsidal`, `Oktara`, `Collima` |

---

## Repository Layout

```text
TESSERON/
├── Cargo.toml                                # Unified Rust workspace (clippy::undocumented_unsafe_blocks = "deny")
├── assets/
│   ├── tesseron_banner.svg                   # Project header banner
│   └── tesseron_architecture.svg             # 6-engine closed-loop architectural schematic
├── crates/
│   ├── zevrik-fabric/                        # 64B atomic seqlock, capability slab arena, TAI clock, wireframes
│   ├── zevrik-e3/                            # NVIDIA Aerial E3 SharedMemoryHeader v1.1.0 (/dev/shm) ring adapter
│   ├── kymara-phy/                           # Typestate CUDA-Graph + TensorRT FP16 Neural PHY, RBIR LUT, HARQ-IR
│   ├── kovara-sdf/                           # #![forbid(unsafe_code)] 3D ISAC, sub-bin CA-CFAR, NeuralMTI, Fresnel TTA
│   ├── apsidal-sdk/                          # #![no_std] wasm32::v128 SIMD128 DU reflex guest SDK
│   ├── apsidal-du/                           # Wasmtime 27 Cranelift AOT pool, <200 ns spare swap, 734 KiB GPU hostcall
│   ├── oktara-upf/                           # #![forbid(unsafe_code)] TBS-atomic pruner, BN registry, QUIC RFC 9221 UPF
│   ├── collima-twin/                         # #![forbid(unsafe_code)] 28 GHz DTIL EM/HARQ calibrator & RCU hot-swapper
│   └── tesseron-bench/                       # #![forbid(unsafe_code)] 6-way Munich HIL ablation & Aerial E3 OTA replay
├── python/
│   ├── kymara_models/export_kymara_bank.py   # Sionna 2.2 / PyTorch BatchNorm-folded FP16 ONNX/TRT exporter
│   ├── kovara_isac/generate_sionna22_isac.py # 4-cell 28 GHz multi-static ISAC trajectory generator
│   └── collima_rt/dtil_sionna22_forge.py     # Sionna RT 2.2.1 (RCSSolver) EM permittivity & HARQ-IR forge
├── notebooks/
│   └── tesseron_colab_l4_a100_hil.ipynb      # Turnkey Google Colab L4 / A100 GPU HIL runner + Drive storage sync
├── samples/                                  # Schema-exact reference CSVs and Collima DTIL calibration JSON
├── scripts/
│   └── generate_tesseron_figures.py          # Zero-dependency publication vector SVG plot generator
├── paper/
│   └── tesseron_shell_template.tex           # Venue-neutral structural LaTeX shell (full paper stored in private Drive)
└── docs/
    ├── ARCHITECTURE.md                       # Deep crate architecture, #[repr(C)] byte layouts & verification gates
    ├── REPRODUCIBILITY.md                    # Local deterministic & Google Colab L4/A100 GPU reproduction guide
    ├── DRIVE_AND_ENGINE_INDEX.md             # Six-engine roster & Google Drive storage lake index
    ├── MASTER_BLUEPRINT.md                   # Research thesis, mathematical formulation & roadmap
    └── legacy_dossiers/                      # Archived BorrowPHY, Ferricage, GlintSDF, and PithRoute dossiers
```

---

## Quickstart & Reproducibility

Full instructions for both CPU-deterministic and NVIDIA L4/A100 GPU execution are documented in **[`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md)**.

```bash
# 1. Formatting & strict Clippy safety lint gate
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings

# 2. Full release LTO verification suite (unit tests + 5 compile_fail DMA proofs + 8 zero-alloc gates)
cargo test --workspace --release -- --nocapture

# 3. Run 6-way Munich 28 GHz Fresnel knockout ablation, Aerial E3 v1.1.0 OTA replay & SVG plot generation
cargo run --release -p tesseron-bench --bin run_tesseron_ablation -- /tmp/tesseron_benchmarks
python3 scripts/generate_tesseron_figures.py --in-dir /tmp/tesseron_benchmarks --out-dir /tmp/tesseron_benchmarks
```

To run Hardware-in-the-Loop GPU exports and **NVIDIA Sionna 2.2.1 + TensorRT FP16** evaluations on **Google Colab (L4 / A100)** synced with Google Drive, open **[`notebooks/tesseron_colab_l4_a100_hil.ipynb`](notebooks/tesseron_colab_l4_a100_hil.ipynb)**.
