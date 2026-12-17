# TESSERON v2.0.0 — NVIDIA DevTools & Unified 5-Repository Hardware Evidence Pack

![TESSERON NVIDIA DevTools & Formal Verification Proof Card](nvidia_devtools_proof_card.svg)

This directory archives the verbatim **NVIDIA DevTools** (`nvidia-smi`, `nvcc`, `trtexec`, `nsys`, `ncu`, **NVIDIA Sionna 2.2.1**) hardware attestations and cross-repository verification ledger underpinning the **TESSERON** unified 5-repository 6G AI-RAN stack.

> **Scientific Honesty & Scope Separation:**
> - **Tier 1 (Real NVIDIA A100 GPU DevTools Proofs)** were executed on live **NVIDIA A100-SXM4-40GB** and **A100-SXM4-80GB** GPUs (`Driver 580.82.07`, `CUDA 13.0 V13.0.88`, `TensorRT 11.5.0.63`, `Nsight Systems 2025.3.1.0`, `Nsight Compute 2025.3.1.0`, `Sionna 2.2.1`) across the four vertical engine repositories (`BorrowPHY v3.0.1`, `Ferricage v2.0.0`, `GlintSDF v1.0.0`, `PithRoute v2.0.1`).
> - **Tier 2 (Unified End-to-End Closed-Loop TESSERON v2.0 FR2 $\mu=2$ Evaluation)** executes deterministically on CPU/Linux (`Host CPU` latency measured live via `CLOCK_MONOTONIC` TAI alongside separate, explicitly disclosed GPU TensorRT stage timings) and reproduces end-to-end on NVIDIA L4/A100 GPUs via [`notebooks/tesseron_colab_l4_a100_hil.ipynb`](../../notebooks/tesseron_colab_l4_a100_hil.ipynb).

---

## 1. Verbatim NVIDIA A100 DevTools Inventory (Captured 2026-12-17 UTC)

```text
=== nvidia-smi (A100-SXM4-40GB / BorrowPHY v3.0.1 & PithRoute v2.0.1) ===
NVIDIA-SMI 580.82.07              Driver Version: 580.82.07      CUDA Version: 13.0
GPU 0: NVIDIA A100-SXM4-40GB (40960 MiB, P0, ECC 0)

=== nvidia-smi (A100-SXM4-80GB / GlintSDF v1.0.0 & Ferricage v2.0.0) ===
NVIDIA-SMI 580.82.07              Driver Version: 580.82.07      CUDA Version: 13.0
GPU 0: NVIDIA A100-SXM4-80GB (81920 MiB, P0, ECC 0)

=== nvcc --version ===
Cuda compilation tools, release 13.0, V13.0.88
Build cuda_13.0.r13.0/compiler.36424714_0

=== trtexec --version ===
11.5.0.63

=== nsys --version ===
NVIDIA Nsight Systems version 2025.3.1.0

=== ncu --version ===
NVIDIA (R) Nsight Compute Command Line Profiler Version 2025.3.1.0 (build 36398880)
```

---

## 2. Five-Repository Verified Hardware & Formal Proof Ledger

| Repository & Release | TESSERON Engine | Hardware / Toolchain | Headline Verified DevTools / Formal Proof | Companion Evidence Link |
| :--- | :--- | :--- | :--- | :--- |
| **[`BorrowPHY v3.0.1`](https://github.com/DuhItzAniket/BorrowPHY)** | `Kymara` (Class A L1 PHY) | A100-SXM4-40GB · CUDA 13.0 · TRT 11.5 · `nsys`/`ncu` 2025.3 | **`92.5 µs` P50 / `102.8 µs` Max** CUDA Graph (`6 RB`), **`105.7 µs`** full safe L1 (`eCPRI BFP9 + Graph + HARQ + LDPC + CRC-24A`), **`8,045 → 400`** `nsys` driver calls (`20.1×` fewer), **140k-block** 4-RX MIMO OOD BLER (`89.6×` lower at `50 m/s`), `32.0×` faster than Sionna GPU LMMSE, `3.84%` unsafe TCB. | [`BorrowPHY/docs/evidence`](https://github.com/DuhItzAniket/BorrowPHY/tree/main/docs/evidence) |
| **[`Ferricage v2.0.0`](https://github.com/DuhItzAniket/Ferricage)** | `Apsidal` (Class B Wasm DU) | A100-SXM4-80GB · Sionna 2.2.1 · `Wasmtime 51.0.1` · Linux RT | **`1.50 ± 0.24 µs` P99** SIMD128 (`177` `v128` ops) vs. WASI-P2 WIT (`2.64 µs`) and **C++20 `-O3` Docker TCP xApp (`4,236.8 µs` P99 = `2,825×` slower)**; **`344 ns`** hot-spare swap across 5 rogue attacks (`0` RT allocs/syscalls); **`123 ns`** RCU swap; `100`-UE `1.65 µs` P99 (`ru_nivcsw: 633 → 1`); **573,440** A100 LDPC5G codewords. | [`Ferricage/benchmarks`](https://github.com/DuhItzAniket/Ferricage/tree/main/benchmarks) |
| **[`GlintSDF v1.0.0`](https://github.com/DuhItzAniket/GlintSDF)** | `Kovara` (Class C 3D ISAC) | A100-SXM4-80GB · Sionna RT 2.2.1 · `nsys 2025.3` | **`0.35 µs` P50** (`0` drops) comm isolation under `25×` sensing storms vs. `15.5 ms` P99 `Mutex`; **`89.5%` Munich / `85.5%` zero-shot Étoile** (`60 KiB` `16×16` Micro-Doppler CNN vs. `57.8%` heuristic); **`nsys` launch-wall proof** (`44.4 µs` GPU compute vs. `~106 µs` eager CUDA launches). | [`GlintSDF/docs/evidence`](https://github.com/DuhItzAniket/GlintSDF/tree/main/docs/evidence) |
| **[`PithRoute v2.0.1`](https://github.com/DuhItzAniket/PithRoute)** | `Oktara` (Class D Semantic UPF) | A100-SXM4-40GB · Sionna 2.2.1 · `nsys 2025.3` (`5,503` kernels) | **TR 38.901 TDL-C OFDM**: INT8 Lagrangian R-D + BatchNorm mean-shift achieves **`4.9×` accuracy over FP16 IP+HARQ at `12 dB`** (`51.8%` BW saved), **`53.9×` lower P99**, **`+41.0 pp` at `3 dB`**, `18.51 µs` P50 / `12.20 Gbps` at 100 sessions, `0` allocs over 500 GTP-U/PFCP packets. | [`PithRoute/docs/devtools_proof`](https://github.com/DuhItzAniket/PithRoute/tree/main/docs/devtools_proof) |
| **[`TESSERON v2.0.0`](https://github.com/DuhItzAniket/TESSERON)** | Full Closed-Loop 6-Engine Stack (`+ Zevrik & Collima`) | Rust `1.100` · `Wasmtime 51.0.2` · **Miri Tree Borrows** · **Loom** · **`rustsec/audit-check@v2`** | Surrogate-free **FR2 `28 GHz` $\mu=2$ (`132 RB`, `250 µs` slot)** 50-seed Monte Carlo 6-way knockout ablation (`95%` Bootstrap CIs), `0` Miri UB, `0` Loom failures, `0` CVEs, `0` RT heap allocs, and turnkey Colab L4/A100 DevTools runner. | [`notebooks/tesseron_colab_l4_a100_hil.ipynb`](../../notebooks/tesseron_colab_l4_a100_hil.ipynb) |
