# Ferricage — Benchmarks, Baselines & Wireless KPIs

All raw CSV data and vector SVG charts are archived inside [`data/`](data/).

---

## 1. 5-Baseline Systems Evaluation & Multi-UE Scaling

**Hardware / Toolchain:** Linux `x86_64` (Intel Xeon `2.30 GHz`, 2 vCPU), Rust `1.100`, Wasmtime `27` (Cranelift `OptLevel::Speed`, Wasm `simd128` + `bulk-memory`, Pooling Allocator), GCC `g++ -O3 -march=native -std=c++20`, Docker Engine (`python:3.12-slim`), `hdrhistogram` (3 significant digits), Linux RT core pinning (`--pin-core 0`).  
**Raw Data:** [`data/ferricage_eval_results.csv`](data/ferricage_eval_results.csv)

| Scenario | UEs | Invocations | Cold-Start (µs) | Mem (KiB) | P50 (µs) | P99 (µs) | P99.9 (µs) | P99.99 (µs) | Jitter (µs) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Native C++20 In-Proc (`-O3`) | 1 | 10k | 0.0 | 4 | 0.317 | 0.339 | 0.522 | 40.871 | — |
| Native Rust In-Proc (Unsafe) | 1 | 10k | 0.0 | 4 | 0.347 | 0.425 | 0.703 | 30.463 | 0.790 |
| Local Python IPC (Pipe) | 1 | 5k | 285,501.0 | 14,500 | 50.047 | 144.511 | 287.231 | 457.471 | 21.101 |
| O-RAN xApp (TCP/JSON RPC) | 1 | 5k | 297,001.9 | 38,000 | 91.263 | 256.255 | 598.015 | 1,386.495 | 46.830 |
| **Docker xApp (Live Container)** | 1 | 5k | 1,915,726.8 | 8,616 | 318.532 | 704.326 | 1,605.762 | 3,001.093 | 120.054 |
| **Ferricage AOT (1 UE)** | 1 | 10k | 258.5 | 128 | 0.780 | 0.848 | 13.679 | 33.599 | 0.754 |
| **Ferricage AOT (10 UEs)** | 10 | 10k | 295.7 | 1,280 | 0.774 | 0.878 | 4.051 | 38.527 | 1.022 |
| **Ferricage AOT (50 UEs)** | 50 | 10k | 704.8 | 6,400 | 0.847 | 1.929 | 49.215 | 8,265.727 | 124.759 |
| **Ferricage AOT (100 UEs)** | 100 | 20k | 1,530.2 | 12,800 | 0.851 | 1.589 | 20.735 | 35.007 | 80.499 |
| **Ferricage Fuel (100k TTIs)** | **1** | **100k** | **126.1** | **128** | **0.764** | **0.833** | **6.679** | **42.239** | **1.179** |
| Ferricage Epoch-Only (100k TTIs) | 1 | 100k | 126.1 | 128 | 0.974 | 1.367 | 342.527 | 4,095.999 | 72.042 |
| **Ferricage Fault Stress (199 Faults)** | **8** | **80k** | **231.1** | **1,024** | **0.802** | **1.257** | **27.935** | **8,048.6** | — |

### Additional Microbenchmarks
- **AOT Artifact Size:** `39 KiB` native `.cwasm` (compiled in `~8.5–13 ms`).
- **Zero-Copy vs. Scalar-Marshaled ABI (50,000 TTIs):**
  - Zero-Copy `SharedMailbox`: `P50 = 0.852 µs`, `P99 = 0.982 µs`
  - Scalar-Marshaled (WASI-P2 style): `P50 = 0.936 µs`, `P99 = 1.028 µs` (`9.9%` median overhead reduction from zero-copy mailbox).
- **2-Cell Parallel DU Sharding (Cores 0 & 1):** `100,000 TTIs` in `196.81 ms` → **`508,112 TTIs/sec`** aggregate throughput (`0` dropped slots).
- **Isolated Fault Recovery (199 Faults across 8 UEs):** `P50 = 13.24 µs`, `P99 = 49.18 µs`, `0` dropped adjacent cell slots ([`data/fault_isolation_timeline.csv`](data/fault_isolation_timeline.csv)).

---

## 2. Real NVIDIA L4 GPU Sionna 3GPP TR 38.901 Wireless KPIs (1.6M UE-Slots)

Generated on an **NVIDIA L4 GPU** (20.8 GB VRAM, Google Colab+) using **NVIDIA Sionna 1.x** (`sionna.phy.channel.tr38901`).  
**Raw Data:** [`data/kpi_sionna_cdl_a_fr1_50k.csv`](data/kpi_sionna_cdl_a_fr1_50k.csv), [`data/kpi_sionna_cdl_c_fr2_100k.csv`](data/kpi_sionna_cdl_c_fr2_100k.csv), [`data/kpi_sionna_tdl_a_highdoppler_50k.csv`](data/kpi_sionna_tdl_a_highdoppler_50k.csv)

| NVIDIA Sionna GPU Regime | Policy | Avg BLER | Effective Goodput | Parity vs. FP32 | Gain vs. CQI+OLLA |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **FR1 `CDL-A`** (400k slots, 3.5 GHz, 3 m/s) | 3GPP CQI + OLLA | 16.67% | 1.274 bps/Hz | 95.55% | — |
| | Sionna FP32 Teacher | 14.11% | 1.333 bps/Hz | 100.00% | +4.6% |
| | **Ferricage INT8 Wasm** | **14.42%** | **1.334 bps/Hz** | **100.05%** | **+4.7%** |
| **FR2 `CDL-C`** (800k slots, 28 GHz, 15 m/s) | 3GPP CQI + OLLA | 32.09% | 0.885 bps/Hz | 94.84% | — |
| | Sionna FP32 Teacher | 29.18% | 0.933 bps/Hz | 100.00% | +5.4% |
| | **Ferricage QAT MLP** (740k held-out, `85.98%` top-1) | **28.36%** | **0.914 bps/Hz** | **97.97%** | **+3.3%** |
| **FR2 `TDL-A`** (400k slots, 28 GHz, 33 m/s, 3,080 Hz Doppler) | 3GPP CQI + OLLA | 60.22% | 0.249 bps/Hz | 88.57% | — |
| | Sionna FP32 Teacher | 59.21% | 0.281 bps/Hz | 100.00% | +12.9% |
| | **Ferricage INT8 Wasm** | **59.46%** | **0.284 bps/Hz** | **101.00%** | **+14.1%** |

---

## 3. Embedded Figures (`data/figures/`)

- [`fig1_latency_comparison.svg`](data/figures/fig1_latency_comparison.svg) — Log-scale P50/P99/P99.9 across all 5 baselines + Fuel vs. Epoch ablation
- [`fig2_multi_ue_scaling.svg`](data/figures/fig2_multi_ue_scaling.svg) — 1–100 concurrent UEs latency & bounded `128 KiB/UE` linear memory scaling
- [`fig3_wireless_kpis.svg`](data/figures/fig3_wireless_kpis.svg) — 1.6M-slot NVIDIA L4 GPU Sionna effective goodput across `CDL-A`, `CDL-C`, and `TDL-A`
- [`fig4_fault_isolation_timeline.svg`](data/figures/fig4_fault_isolation_timeline.svg) — Per-TTI noisy-neighbor isolation timeline (Neighbor UE `#1` vs. Rogue UE `#0`)
