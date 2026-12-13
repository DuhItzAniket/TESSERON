# BorrowPHY — Verified Hardware Benchmarks & Safety Evaluation

All GPU measurements were collected on a real **NVIDIA A100 (`sm_80`) GPU** running **CUDA 12+ and TensorRT 11.5**. Raw CSVs and Nsight Systems logs are included in [`assets/`](assets/).

---

## 1. Three-Way GPU Throughput Across 5G NR Bandwidths (Python Sionna vs. C++17 vs. BorrowPHY Rust)

![Three-Way A100 Throughput](assets/three_way_speedup.svg)

| 5G NR PUSCH Profile | Runtime | Streams | Throughput (slots/s) | Coded Mbps | P50 (µs) | P99.9 (µs) | Speedup vs. Eager | vs. `@tf.function` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **6 RB Compact** (2 RX, 16-QAM) | Python Sionna (Eager) | 1 | 21.2 | 0.09 | 46,851.8 | 52,739.3 | 1.0× | 0.06× |
| | Python Sionna (`@tf.function`) | 1 | 384.7 | 1.55 | 2,586.6 | 3,714.7 | 18.1× | 1.00× |
| | C++17 TensorRT (TF32) | 2 | 3,876.8 | 15.63 | 506.9 | 792.7 | 182.4× | 10.08× |
| | **BorrowPHY Rust (TF32)** | 2 | **3,942.6** | **15.90** | **504.1** | **736.1** | **185.5×** | **10.25×** |
| | **BorrowPHY Rust (FP16)** | 2 | **4,285.8** | **17.28** | **463.2** | — | **201.7×** | **11.14×** |
| **51 RB / 20 MHz** (4 RX, 16-QAM) | Python Sionna (Eager) | 1 | 21.6 | 0.74 | 45,955.0 | 48,693.5 | 1.0× | 0.06× |
| | Python Sionna (`@tf.function`) | 1 | 351.8 | 12.06 | 2,797.7 | 4,112.4 | 16.3× | 1.00× |
| | C++17 TensorRT (TF32) | 4 | 3,528.5 | 120.93 | 1,123.8 | 1,543.9 | 163.1× | 10.03× |
| | **BorrowPHY Rust (TF32)** | 3 | **3,520.9** | **120.67** | **844.8** | **1,271.1** | **162.8×** | **10.01×** |
| | **BorrowPHY Rust (FP16)** | 4 | **4,019.1** | **137.74** | **978.1** | — | **185.9×** | **11.42×** |
| **273 RB / 100 MHz** (4 RX, 64-QAM) | Python Sionna (Eager) | 1 | 20.6 | 5.68 | 48,190.6 | 52,310.5 | 1.0× | 0.09× |
| | Python Sionna (`@tf.function`) | 1 | 220.1 | 60.56 | 4,486.4 | 5,212.9 | 10.7× | 1.00× |
| | C++17 TensorRT (TF32) | 3 | 819.3 | 225.45 | 3,658.9 | 3,945.5 | 39.7× | 3.72× |
| | **BorrowPHY Rust (TF32)** | 3 | **819.4** | **225.48** | **3,663.3** | **4,053.0** | **39.7×** | **3.72×** |
| | **BorrowPHY Rust (FP16)** | 3 | **823.2** | **226.54** | **3,639.1** | — | **39.9×** | **3.74×** |

---

## 2. Strongly-Typed FP16 + Half-Bandwidth DMA & Nsight Systems Profiling

![FP16 vs TF32 Latency](assets/fp16_vs_tf32_speedup.svg)

### Strongly-Typed FP16 vs. TF32/FP32 Summary (`assets/fp16_gpu_sweep.csv`)
| 5G NR Profile (`S`) | BorrowPHY TF32 (Slots/s / P50) | BorrowPHY FP16 (Slots/s / P50) | C++17 FP16 (Slots/s / P50) | FP16 Speedup |
|---|---:|---:|---:|---:|
| 6 RB Compact (`S=1`) | 2,925.1 / 340.7 µs | **3,718.9 / 267.8 µs** | 3,722.1 / 268.0 µs | **+27.1%** (`-21.4%` P50) |
| 6 RB Compact (`S=2`) | 3,942.6 / 504.1 µs | **4,285.8 / 463.2 µs** | 4,367.7 / 453.3 µs | **+8.7%** (`-8.1%` P50) |
| 51 RB / 20 MHz (`S=1`) | 1,952.2 / 509.7 µs | **2,233.6 / 447.2 µs** | 2,211.7 / 451.8 µs | **+14.4%** (passes $\mu=1$ `500 µs`!) |
| 51 RB / 20 MHz (`S=4`) | 3,419.2 / 1,146.9 µs | **4,019.1 / 978.1 µs** | 4,084.3 / 975.0 µs | **+17.5%** (`-14.7%` P50) |
| 273 RB / 100 MHz (`S=1`) | 646.8 / 1,542.7 µs | **732.6 / 1,364.1 µs** | 729.5 / 1,370.1 µs | **+13.3%** (`39.4%` lower jitter vs C++) |
| 273 RB / 100 MHz (`S=3`) | 819.4 / 3,663.3 µs | **823.2 / 3,639.1 µs** | 822.8 / 3,641.2 µs | **+0.5%** (`226.54 Mbps`) |

### NVIDIA Nsight Systems (`nsys`) Hardware Proof (`assets/nsys_fp16_summary.txt`)
| Nsight Metric (350 slots, `S=3`, 6 RB) | TF32 / FP32 I/O | Strongly-Typed FP16 | Improvement |
|---|---:|---:|---:|
| Primary GEMM Kernel (avg) | `11.46 µs` (`tf32`) | **`7.39 µs`** (`sm80_xmma_f16f16`) | **1.55× faster** |
| Total GPU Compute / Slot | `287.7 µs` | **`213.1 µs`** | **-25.9%** |
| H2D Pinned PCIe DMA (median) | `3.10 µs` (16 KB) | **`1.60 µs`** (8 KB) | **1.94× faster** |
| D2H Pinned PCIe DMA (median) | `2.66 µs` (16 KB) | **`2.24 µs`** (8 KB, StdDev `75.9 ns`) | **-15.8%** |
| Total DMA % of GPU Time | `2.13%` | **`1.88%`** | Zero pageable staging |

---

## 3. Multi-Stream Latency Scaling & Open-Loop 5G NR $\mu=1$ / $\mu=2$ Compliance

![Latency P50 & P99.9 Scaling](assets/latency_p50_p999.svg)

### Open-Loop Paced Real-Time Arrival Results (`S=3`, 3,000 slots/point, 6 RB)
| Arrival Period & Engine | Offered Rate | P50 (µs) | P99 (µs) | P99.9 (µs) | Max (µs) | Deadline Miss | Drops |
|---|---:|---:|---:|---:|---:|---:|---:|
| `500 µs` ($\mu=1$, LayerNorm TF32) | 2,000.2/s | 340.6 | 381.6 | 452.9 | 485.5 | **0.00%** | 0.00% |
| `350 µs` (1.43×, LayerNorm TF32) | 2,857.2/s | 337.8 | 828.4 | 1,154.5 | 1,173.9 | 8.90% | 0.00% |
| `250 µs` ($\mu=2$, LayerNorm TF32) | 3,720.8/s | 35,392.5 | 56,215.5 | 56,676.1 | 56,706.0 | 100.00% | — |
| **`250 µs` ($\mu=2$, BatchNorm-Folded FP16 DeepRx)** | **4,000.7/s** | **128.1** | **135.3** | **154.3** | **183.5** | **0.00%** | **0.00%** |

---

## 4. Real 3GPP CDL-C High-Mobility (`30 m/s`) + 5G NR LDPC Coded BLER

![3GPP CDL-C Coded BLER](assets/cdlc_ldpc_bler.svg)

Evaluated in NVIDIA Sionna over **3GPP TR 38.901 CDL-C** (`3.5 GHz`, `300 ns` delay spread, **`30 m/s = 108 km/h`** UE mobility, 16-QAM, 5G NR LDPC `R=0.5`, 20 BP iterations, 200 transport blocks per SNR point; raw CSV in [`assets/cdlc_ldpc_bler.csv`](assets/cdlc_ldpc_bler.csv)):

| $E_b/N_0$ (dB) | Classical LS+LMMSE BLER | Sionna FP32 DeepRx | **BorrowPHY TRT 11.5 FP16** | LLR MAE | Bit Agreement |
|---:|---:|---:|---:|---:|---:|
| 0.0 | 1.0000 | 1.0000 | **1.0000** | 2.29e-03 | 99.957% |
| 4.0 | 1.0000 | 1.0000 | **1.0000** | 3.51e-03 | 99.959% |
| 6.0 | 1.0000 | 0.1700 | **0.1700** | 5.18e-03 | 99.960% |
| 8.0 | 0.3350 | 0.0450 | **0.0450** | 7.50e-03 | 99.959% |
| 10.0 | 0.1200 | 0.0000 | **0.0000** | 9.67e-03 | 99.965% |
| 12.0 | 0.0200 | 0.0000 | **0.0000** | 1.16e-02 | 99.968% |
| 16.0 | 0.0100 | 0.0000 | **0.0000** | 1.30e-02 | 99.974% |

- **> 4 dB coding gain** over classical 5G NR LS+LMMSE at `BLER = 0.1` (eliminating LMMSE's Doppler error floor).
- **100.00% identical coded BLER** to 4 decimal places between Sionna FP32 and BorrowPHY strongly-typed FP16.

---

## 5. Compile-Time Memory Safety vs. C++17 Dynamic Sanitizers (`assets/sanitizer_study.md`)

All 5 baseband bugs compile cleanly under `g++ -std=c++17 -O3 -Wall -Wextra -Werror` (`cpp_baseline/bug_injection.cpp`):

| Configuration | Bugs Caught | Throughput (Slots/s, mock CPU) | Relative Slowdown | Production Viable for 6G RAN? |
|---|---:|---:|---:|---|
| **BorrowPHY (Safe Rust)** | **5 / 5 (Compile-Time)** | **308,593.2** | **0.42× (2.4× faster)** | **Yes (0% runtime cost)** |
| C++17 Plain (`-O3`) | 0 / 5 (4 silent, 1 SIGSEGV) | 128,366.0 | 1.00× | Unsafe (silent payload corruption) |
| C++17 + GCC 13.3 ASan | 2 / 5 (misses all 3 DMA/stream races) | 46,004.4 | **2.79× slower** | No |
| C++17 + GCC 13.3 TSan | 5 / 5 CPU-only (blind to PCIe DMA) | 14,005.0 | **9.17× slower** | No |
