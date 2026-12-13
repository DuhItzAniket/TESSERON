# GlintSDF — Verified Benchmarks, ONNX Model Spec & Asset Inventory

All measurements below were collected on `v0.2.0` (`8f6912e`) replaying the **3D NVIDIA Sionna RT (Mitsuba 3) Munich street-canyon dataset** (`munich_sionna_4cell.bin`: 28 GHz, 400 MHz, 240 CPIs × 4 gNB cells = 960 Range-Doppler maps, 4 interleaved 6G communication frames per sensing echo) on Linux x86\_64 (Ubuntu 24.04, 2 vCPUs, Rust 1.100 release LTO, Go 1.24.3, Python 3.12, ONNX Runtime 1.32.0).

---

## 1. Multi-Cell Scaling (1 → 16 Concurrent gNB Cells)

| System | Cells | Alerts | E2E P50 | E2E P99 | E2E P99.9 | Cleave P50 | Weft P50 | GCs | F1 | 2D Pos RMSE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **GlintSDF (CFAR)** | 1 | 224 | 177.9 μs | 1,827.8 μs | 5,505.0 μs | 102.1 μs | 76.2 μs | **0** | 0.982 | 4.31 m |
| **GlintSDF (Live ORT)** | 1 | 216 | 250.6 μs | 799.7 μs | 2,492.4 μs | 89.7 μs | 143.2 μs | **0** | **1.000** | 3.09 m |
| GoSDF (GC) | 1 | 222 | 257.9 μs | 1,413.6 μs | 1,440.2 μs | 254.4 μs | 3.5 μs | 0 | 0.986 | — |
| PythonSDF (ORT) | 1 | 216 | 713.5 μs | 1,280.1 μs | 3,618.1 μs | 556.3 μs | 150.1 μs | PyGC | 1.000 | — |
| **GlintSDF (CFAR)** | 4 | 219 | **291.1 μs** | **720.9 μs** | **841.7 μs** | 161.5 μs | 118.4 μs | **0** | **0.993** | **3.84 m** |
| **GlintSDF (Live ORT)** | 4 | 216 | **432.6 μs** | 1,366.0 μs | 2,054.1 μs | 173.1 μs | 239.2 μs | **0** | **1.000** | **0.97 m** |
| Rust MutexBaseline | 4 | 890 | 148.4 μs | 385.5 μs | 478.2 μs | 143.7 μs | 4.7 μs | 0 | 0.391 | 12.12 m |
| GoSDF (GC) | 4 | 891 | 556.5 μs | 1,011.2 μs | 1,903.5 μs | 553.0 μs | 3.3 μs | 2 | 0.390 | — |
| PythonSDF (ORT) | 4 | 864 | 2,032.6 μs | 4,712.5 μs | 7,117.0 μs | 1,846.7 μs | 172.2 μs | PyGC | 0.400 | — |
| **GlintSDF (CFAR)** | 8 | 234 | **518.4 μs** | **879.6 μs** | **1,197.1 μs** | 195.5 μs | 309.2 μs | **0** | **0.960** | — |
| **GlintSDF (Live ORT)** | 8 | 217 | **905.7 μs** | 5,091.3 μs | 8,937.5 μs | 265.2 μs | 561.2 μs | **0** | **0.998** | — |
| GoSDF (GC) | 8 | 1,782 | 974.4 μs | 1,962.7 μs | 2,674.7 μs | 970.2 μs | 3.3 μs | 4 | 0.216 | — |
| PythonSDF (ORT) | 8 | 1,728 | 4,166.7 μs | 11,023.4 μs | 17,261.0 μs | 3,982.8 μs | 209.2 μs | PyGC | 0.222 | — |
| **GlintSDF (CFAR)** | 16 | 240 | **1,118.2 μs** | 5,881.9 μs | 8,273.9 μs | 258.6 μs | 806.4 μs | **0** | **0.947** | — |
| **GlintSDF (Live ORT)** | 16 | 221 | **1,186.8 μs** | 6,336.5 μs | 7,086.1 μs | 284.7 μs | 874.5 μs | **0** | **0.989** | — |
| GoSDF (GC) | 16 | 3,564 | 1,788.2 μs | 4,288.8 μs | 5,309.8 μs | 1,784.8 μs | 3.2 μs | 7 | 0.114 | — |
| PythonSDF (ORT) | 16 | 3,456 | 26,024.8 μs | 37,032.1 μs | 47,467.2 μs | 25,700.6 μs | 272.2 μs | PyGC | 0.118 | — |

---

## 2. Sustained 15-Second Stress Test (4 Cells, `/proc/self/statm` RSS)

| System | RSS Min (MiB) | RSS Max (MiB) | RSS Drift | Windowed P50 Range | GC Activity |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **GlintSDF (Rust + CFAR)** | **29.17** | **29.17** | **0.00 MiB** | 261–368 μs | **0 GC cycles** |
| **GlintSDF (Rust + Live ORT)** | 58.05 | 59.46 | +1.41 MiB | 363–490 μs | **0 GC cycles** |
| GoSDF (Goroutines + GC) | 25.27 | 35.83 | +10.56 MiB | 485–605 μs | 6 GC cycles |
| PythonSDF (Queue + NumPy + ORT) | 73.64 | 75.42 | +1.78 MiB | 1,960–2,380 μs | 570 GC collections |

---

## 3. Communication-Plane Isolation Under Sensing Spikes

| Sensing Burst Ratio | GlintSDF Comm P50 | GlintSDF Comm Drops | GlintSDF Stale Echoes Evicted | Shared Mutex Comm P50 |
| ---: | ---: | ---: | ---: | ---: |
| **1×** | 0.9 μs | 0 | 1,468 | 1.0 μs |
| **5×** | 0.9 μs | 0 | 7,468 | 1.2 μs |
| **10×** | 0.9 μs | 0 | 14,968 | 1.7 μs |
| **25×** | **0.9 μs** | **0** | 37,468 | **3.3 μs** (3.3× slower) |

---

## 4. Range-Invariant `DopplerNet` ONNX Specification

- **File**: `range_doppler_cnn.onnx` (**19.4 KiB**, ONNX opset 18, IR v9)
- **Input**: `range_doppler` — `float32[1, 1, 32, 64]` (normalized `(power_db + 120.0) / 120.0` clamped to `[0, 1]`)
- **Output**: `logits` — `float32[1, 4]` (`[Clutter, Pedestrian, Vehicle, Uav]`)
- **Graph**: `ReduceMax(axis=3)` + `ReduceMean(axis=3)` → `Concat(axis=2)` → `Flatten` (`64`) → `Gemm(64→48)` → `ReLU` → `Gemm(48→32)` → `ReLU` → `Gemm(32→4)`
- **Held-Out Validation (192 / 960 3D Sionna RT Munich Maps, ORT Verified)**:
  - Overall single-cell accuracy: **96.35%**
  - Clutter F1: **1.000** · Pedestrian F1: **1.000** · Vehicle F1: **0.935** · UAV F1: **0.942**
  - Fused 4-cell F1 in `WeftSDF`: **1.000**

---

## 5. Google Drive Asset Inventory (`MyDrive/GlintSDF/`)

| Asset | Drive Folder | Google Drive File ID | Size / Notes |
| :--- | :--- | :--- | :--- |
| **Root Folder `GlintSDF`** | `MyDrive/GlintSDF/` | `1JAVhiiPZTMiRehurfZVyRINbJRruuUOr` | Top-level project storage |
| **`munich_sionna_4cell.bin`** | `datasets/` (`1qTgme1Ba6jQxfzDQEkaaJKUxLd5FPgNJ`) | `1XXP_pPoaru_SE1n9x0T3Ncvz-8U1aX3G` | 15.0 MB · 3D Sionna RT Munich (240 CPIs × 4 gNBs) |
| **`munich_sionna_4cell.labels.json`** | `datasets/` | `1gGkZyDlT9PeThDsm9CBkkTHDa95QqJVe` | 43.0 KB · Ground-truth labels & geometry |
| **`range_doppler_cnn.onnx`** | `models/` (`1vulls70dl39FJmm7cAVZthu3BC_rEENq`) | `1RgR6drVAkhqJtO4t9jzS-Uax8mKeDQs2` | 19.4 KiB · Range-Invariant DopplerNet (opset 18) |
| **`01_sionna_rt_isac_and_onnx_train.ipynb`** | `notebooks/` (`13m5FtYeemcLK5kx5xLeEXEhfv8ReW8XE`) | `1xbGtdTUEFOJAttfAAl70f5OynmflcNSg` | Colab+ GPU notebook (Sionna RT 1.x/2.x + DopplerNet) |
| **Benchmarks & Figures** | `benchmarks/` (`1vj85VFXxhIlD8CuYhnQHGsSUHTPkd--N`) | — | All 9 `sionna_*.json` reports + `fig1`–`fig5` (PNG & PDF) |
| **Research Blueprint 4 PDF** | Root Drive | `1j1ykrA4WyMQSyxLPpkI6Pffqz1pzE_qT` | Original SDF architecture specification |

---

## 6. Evaluation Figures

<p align="center">
  <img src="figures/fig1_latency_scaling.png" width="49%" alt="1-16 Cell Latency Scaling"/>
  <img src="figures/fig2_stage_breakdown.png" width="49%" alt="Stage-by-Stage Provenance Breakdown"/>
</p>
<p align="center">
  <img src="figures/fig3_comm_isolation.png" width="49%" alt="Communication-Plane Isolation"/>
  <img src="figures/fig5_memory_stability.png" width="49%" alt="Sustained RSS Memory and Latency Stability"/>
</p>
<p align="center">
  <img src="figures/fig4_range_doppler_heatmap.png" width="82%" alt="3D Sionna RT Munich Range-Doppler Heatmaps"/>
</p>
