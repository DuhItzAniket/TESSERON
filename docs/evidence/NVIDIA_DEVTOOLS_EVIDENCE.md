# TESSERON v2.0.0 — Complete NVIDIA DevTools Screenshot Proof Gallery & Hardware Evidence Pack

This directory is the unified, self-contained **NVIDIA DevTools & Formal Verification Screenshot Proof Gallery** for **TESSERON v2.0.0** and its four production-hardened companion repositories (**`BorrowPHY v3.0.1`**, **`Ferricage v2.0.0`**, **`GlintSDF v1.0.0`**, and **`PithRoute v2.0.1`**). Every PNG proof card and raw `.txt` profiler log below is mirrored directly in this repository and archived in Google Drive (`TESSERON/docs/devtools_screenshots/`).

> **Scientific Honesty & Scope Separation:**
> - **Tier 1 (Real NVIDIA A100-SXM4 GPU DevTools Proofs)** were captured on live **NVIDIA A100-SXM4-40GB** and **A100-SXM4-80GB** GPUs (`Driver 580.82.07`, `CUDA 13.0 V13.0.88`, `TensorRT 11.5.0.63`, `Nsight Systems 2025.3.1.0`, `Nsight Compute 2025.3.1.0`, `NVIDIA Sionna 2.2.1`).
> - **Tier 2 (Unified End-to-End TESSERON v2.0 FR2 $\mu = 2$ Proofs)** capture live **Miri Tree Borrows**, **Loom**, **RustSec `0`-CVE CI**, and the official **`N = 50` Monte Carlo Release LTO** closed-loop evaluation.
> - **Live L4/A100 Colab Capture:** Run **[`notebooks/tesseron_colab_l4_a100_hil.ipynb`](../../notebooks/tesseron_colab_l4_a100_hil.ipynb)** in Google Colab to automatically capture fresh live `nvidia-smi`, `trtexec` (`132-RB` FR2), `nsys`, and `Sionna 2.2.1` PNG screenshots straight into Google Drive (`TESSERON/docs/devtools_screenshots/`).

---

## 1. TESSERON v2.0.0 Unified Proof Cards

### 1.1 Unified NVIDIA DevTools & 5-Repository Summary Card
![TESSERON NVIDIA DevTools & Formal Verification Proof Card](nvidia_devtools_proof_card.png)

### 1.2 Formal Verification (Loom + Miri Tree Borrows), RustSec `0`-CVE Audit & 4/4 CI Proof
![TESSERON Formal Verification & 4/4 CI Proof](tesseron_formal_verification_proof.png)

### 1.3 Official `N = 50` Monte Carlo FR2 $\mu = 2$ (`132 RB`) Surrogate-Free Benchmark Proof
![TESSERON Official 50-Seed FR2 Benchmark Proof](tesseron_50seed_benchmark_proof.png)

---

## 2. Mirrored Companion NVIDIA A100 DevTools Screenshot Proofs

### 2.1 `BorrowPHY v3.0.1` → `Kymara` (Class-A Neural PHY · A100-SXM4-40GB)
- Raw profiler logs: [`devtools_hardware_attestation.txt`](companion_proofs/borrowphy/devtools_hardware_attestation.txt) · [`nsys_fp16_cudagraph_stats.txt`](companion_proofs/borrowphy/nsys_fp16_cudagraph_stats.txt) · [`trtexec_fp16_cudagraph_profile.txt`](companion_proofs/borrowphy/trtexec_fp16_cudagraph_profile.txt)

![BorrowPHY A100 Hardware Attestation](companion_proofs/borrowphy/devtools_hardware_attestation.png)
![BorrowPHY Nsight Systems A100 CUDA Graph Proof](companion_proofs/borrowphy/nsys_a100_cudagraph_proof.png)
![BorrowPHY Nsight Systems TF32 vs FP16 DMA Proof](companion_proofs/borrowphy/nsys_a100_tf32_vs_fp16_proof.png)

### 2.2 `Ferricage v2.0.0` → `Apsidal` (Class-B Wasm DU Sandbox · A100-SXM4-80GB + Sionna 2.2.1)
![Ferricage A100 nvidia-smi Hardware Proof](companion_proofs/ferricage/01_nvidia_smi_hardware_proof.png)
![Ferricage NVIDIA Sionna LDPC5G Environment Proof](companion_proofs/ferricage/02_nvidia_sionna_ldpc_env_proof.png)
![Ferricage Sionna LDPC5G Results Card](companion_proofs/ferricage/03_sionna_ldpc_bler_results_card.png)

### 2.3 `GlintSDF v1.0.0` → `Kovara` (Class-C 3D ISAC · A100-SXM4-80GB + Sionna RT 2.2.1 + `nsys 2025.3`)
- Raw profiler logs: [`gpu_env_proof.txt`](companion_proofs/glintsdf/gpu_env_proof.txt) · [`nsys_stats_summary.txt`](companion_proofs/glintsdf/nsys_stats_summary.txt)

![GlintSDF Sionna RT Munich 3D Scene](companion_proofs/glintsdf/munich_3d_raytraced.png)
![GlintSDF Sionna RT Etoile 3D Zero-Shot Scene](companion_proofs/glintsdf/etoile_3d_raytraced.png)

### 2.4 `PithRoute v2.0.1` → `Oktara` (Class-D Dual-Plane Semantic UPF · A100-SXM4-40GB + Sionna 2.2.1 + `nsys 2025.3`)
- Raw profiler logs: [`nvidia_devtools_inventory.txt`](companion_proofs/pithroute/nvidia_devtools_inventory.txt) · [`nsys_profile_stats.txt`](companion_proofs/pithroute/nsys_profile_stats.txt)

![PithRoute NVIDIA DevTools & Nsight Systems Proof](companion_proofs/pithroute/nvidia_devtools_proof.png)

---

## 3. Verbatim NVIDIA A100 DevTools Toolchain Inventory

```text
=== nvidia-smi (A100-SXM4-40GB / BorrowPHY v3.0.1 & PithRoute v2.0.1) ===
NVIDIA-SMI 580.82.07              Driver Version: 580.82.07      CUDA Version: 13.0
GPU 0: NVIDIA A100-SXM4-40GB (40960 MiB, P0, ECC 0)

=== nvidia-smi (A100-SXM4-80GB / GlintSDF v1.0.0 & Ferricage v2.0.0) ===
NVIDIA-SMI 580.82.07              Driver Version: 580.82.07      CUDA Version: 13.0
GPU 0: NVIDIA A100-SXM4-80GB (81920 MiB, P0, ECC 0)

=== nvcc --version ===
Cuda compilation tools, release 13.0, V13.0.88

=== trtexec --version ===
11.5.0.63

=== nsys --version / ncu --version ===
NVIDIA Nsight Systems version 2025.3.1.0
NVIDIA (R) Nsight Compute Command Line Profiler Version 2025.3.1.0 (build 36398880)
```
