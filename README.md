<p align="center">
  <img src="assets/tesseron_banner.svg" alt="TESSERON v2.0 — Sub-250 µs Spatial-to-Semantic 6G AI-RAN Stack in Memory-Safe Rust" width="100%"/>
</p>

<p align="center">
  <a href="https://github.com/DuhItzAniket/TESSERON/actions/workflows/ci.yml"><img src="https://github.com/DuhItzAniket/TESSERON/actions/workflows/ci.yml/badge.svg" alt="TESSERON v2.0 Rust + Loom + Miri + RustSec CI"/></a>
  <img src="https://img.shields.io/badge/Release-v2.0.0-76B900?style=flat" alt="Release v2.0.0"/>
  <img src="https://img.shields.io/badge/Rust-1.75%2B%20(2021)-000000?logo=rust&logoColor=white" alt="Rust 1.75+"/>
  <img src="https://img.shields.io/badge/NVIDIA%206G-AI%20Aerial%20%C2%B7%20Sionna%202.2.1%20%C2%B7%20TRT%2011.5-76B900?logo=nvidia&logoColor=white" alt="NVIDIA 6G Program"/>
  <img src="https://img.shields.io/badge/DU%20Sandbox-Wasmtime%2051.0.2%20%C2%B7%200%20CVEs-A855F7" alt="Wasmtime 51.0.2 Zero CVEs"/>
  <img src="https://img.shields.io/badge/Memory%20Model-Miri%20Tree%20Borrows%20%2B%20Loom-00D4FF" alt="Miri + Loom Verified"/>
  <img src="https://img.shields.io/badge/Semantic%20UPF-GTP--U%2FPFCP%20%2B%20mTLS%20QUIC%209221-F59E0B" alt="Dual-Plane N3/N6 Semantic UPF"/>
  <img src="https://img.shields.io/badge/RT%20Hot--Path-0%20Heap%20Allocs-10B981" alt="0 Heap Allocations"/>
</p>

---

## Overview

**TESSERON (`v2.0.0`)** is a unified, memory-safe, zero-allocation **6G AI-RAN research stack in Rust** built for the **NVIDIA 6G Developer Program** (`NVIDIA AI Aerial`, `NVIDIA Sionna 2.2.1`, `CUDA 13.0`, `TensorRT 11.5 FP16`, `Nsight Systems / Compute 2025.3`, `Wasmtime 51.0.2 Cranelift AOT`, `3GPP GTP-U/PFCP`, and `mTLS 1.3 QUIC RFC 9221`).

At **28 GHz FR2** ($\mu = 2$, `60 kHz` SCS, **`100 MHz = 132 RB`**, **`250.0 µs` slot deadline**), a dynamic vehicle traversing the first Fresnel zone induces a **`~22 dB` LoS-to-NLoS diffraction cliff** (`ITU-R P.526-15`) within milliseconds. Disaggregated RAN stacks fail catastrophically across four coupled boundaries:
1. Static LoS physical-layer receivers collapse to **`97.49%` coded BLER** under NLoS multipath;
2. Reactive 3GPP TS 38.133 beam failure recovery (`25 ms` / `100`-slot sweep) stalls perception streams while uncalibrated urban EM twins suffer **`38.21%` BLER**;
3. Out-of-process E3/RIC socket IPC (`UnixStream` / TCP Docker xApps) exceeds the `250 µs` Small Cell Forum FAPI P7 deadline (`0.06%` slot hit rate $\rightarrow$ `100%` effective deadline-aware slot error); and
4. Transport-blind reliable streams suffer **`114.69 ms` P99 Head-of-Line (HoL) stalls**, breaking `5.0 ms` Physical-AI actuation deadlines.

**TESSERON** unifies **four hardened vertical repositories** into a single **six-engine closed-loop architecture** (`Sense → Calibrate → Control → Decode → Route`) that clears the `250.0 µs` FR2 $\mu=2$ slot budget in **`162.67 µs` P50** (`36.21 µs` Host CPU + `126.80 µs` GPU TensorRT FP16, **`99.58%` slot hit rate** across $N = 50$ Monte Carlo seeds), backed by **Miri Tree Borrows**, **Loom** weak-memory model checking, **5 `compile_fail` affine DMA proofs**, **`0` RT heap allocations**, **`0` RustSec CVEs**, and **verbatim NVIDIA A100 DevTools hardware proofs**.

---

## Unified Five-Repository 6G AI-RAN Ecosystem

TESSERON serves as the flagship closed-loop integration platform unifying our four production-hardened companion repositories on a shared memory-safety, zero-CVE, and NVIDIA DevTools verification standard:

| Repository & Version | TESSERON Engine | AI-RAN Class | Non-Negotiable Core Contribution & Verified Hardware Proof |
| :--- | :--- | :---: | :--- |
| **[`BorrowPHY v3.0.1`](https://github.com/DuhItzAniket/BorrowPHY)** | **`Kymara`** (`crates/kymara-phy`) | **Class A** *(L1 PHY)* | Affine DMA typestates (**5/5** compile-time hazard proofs vs. `2.79×` ASan / `9.17×` TSan), Vyukov MPMC ring, eCPRI BFP9, A100 CUDA Graph (**`92.5 µs` P50 / `102.8 µs` Max**, `8,045 → 400` `nsys` calls), **140k-block** FR1 4-RX MIMO OOD BLER (`89.6×` lower at `50 m/s`), `32.0×` faster than Sionna GPU LMMSE, `3.84%` unsafe TCB. |
| **[`GlintSDF v1.0.0`](https://github.com/DuhItzAniket/GlintSDF)** | **`Kovara`** (`crates/kovara-sdf`) | **Class C** *(3D ISAC)* | `#![forbid(unsafe_code)]` wait-free comm isolation (**`0.35 µs` P50 / `0` drops under 25× sensing storms** vs. `15.5 ms` P99 `Mutex`), NaN/Inf RF sanitizer, reciprocal OFDM pilot IFFT, `60 KiB` Micro-Doppler CNN (**`89.5%` Munich / `85.5%` zero-shot Étoile**), A100 `nsys` launch-wall proof (`44.4 µs` compute vs. `106 µs` eager CUDA), Rel-19 bistatic 3D FIM-EKF + ITU-R P.526-15 3D box Fresnel. |
| **[`Ferricage v2.0.0`](https://github.com/DuhItzAniket/Ferricage)** | **`Apsidal`** (`crates/apsidal-sdk`, `crates/apsidal-du`) | **Class B** *(Wasm DU)* | Zero-CVE **`Wasmtime 51.0.2`** AOT + SIMD128 (`177` `v128` ops): **`1.50 ± 0.24 µs` P99** vs. WASI-P2 WIT (`2.64 µs`) and **C++20 `-O3` Docker TCP xApp (`4,236.8 µs` P99 = `2,825×` slower)**; **`344 ns`** zero-alloc hot-spare swap across **5 rogue attack vectors**; `123 ns` RCU swap; `100`-UE `1.65 µs` P99 (`ru_nivcsw: 633 → 1`). |
| **[`PithRoute v2.0.1`](https://github.com/DuhItzAniket/PithRoute)** | **`Oktara`** (`crates/oktara-upf`) | **Class D** *(Semantic UPF)* | `#![forbid(unsafe_code)]` dual-plane **N3 (`3GPP GTP-U/QFI + PFCP`) + N6 (`mTLS 1.3 QUIC RFC 9221` + 0-RTT XOR parity)** UPF: INT8 Lagrangian R-D + BatchNorm mean-shift achieves **`4.9×` accuracy over FP16 IP+HARQ at `12 dB` TR 38.901 OFDM** (`51.8%` BW saved), **`53.9×` lower P99**, `18.51 µs` P50 / `12.20 Gbps` at 100 sessions, `0` allocs over 500 GTP-U/PFCP packets. |
| **[`TESSERON v2.0.0`](https://github.com/DuhItzAniket/TESSERON)** | **`Zevrik` + `Collima` + Full Loop** | **Substrate & Async DTIL** | Boehm MSPC-2012 fenced 64 B atomic seqlock + `Box<[UnsafeCell<AlignedBlock>]>` capability arena (**Miri Tree Borrows + Loom verified, `0` UB**), Aerial E3 `v1.1.0` `.e3trace` SHM bridge, Sionna RT 2.2.1 EM calibrator (`0.8207 → 0.0067 dB`), and zero-drop RCU coordinator (**`0 / 802,048` drops**). |

---

## Six-Engine Closed-Loop Architecture

<p align="center">
  <img src="assets/tesseron_architecture.svg" alt="TESSERON v2.0 Six-Engine Closed-Loop Architecture" width="100%"/>
</p>

Detailed `#[repr(C)]` wireframes (`64 B` `ZevrikLinkState`, `16 B` `ZevrikSlotHandle`, `32 B` `ApsidalReflexGrant`, `24 B` `OktaraTileHeader`), Dual-Plane N3/N6 trust boundaries, and formal proofs:
- **[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)** — Deep crate design, binary ABIs & memory-model invariants
- **[`SECURITY.md`](SECURITY.md)** & **[`docs/security/sbom.spdx.json`](docs/security/sbom.spdx.json)** — Zero-Day CVE audit (`Wasmtime 51.0.2`, `0` CVEs across `186` locked crates) & SPDX 2.3 SBOM
- **[`docs/evidence/NVIDIA_DEVTOOLS_EVIDENCE.md`](docs/evidence/NVIDIA_DEVTOOLS_EVIDENCE.md)** — Verbatim **NVIDIA A100-SXM4** (`CUDA 13.0`, `TRT 11.5`, `nsys`/`ncu 2025.3`, `Sionna 2.2.1`) hardware proof pack

<p align="center">
  <img src="docs/evidence/nvidia_devtools_proof_card.svg" alt="TESSERON v2.0 NVIDIA DevTools & Formal Verification Proof Card" width="100%"/>
</p>

---

## Empirical Evaluation (`--release` LTO, Surrogate-Free, $N = 50$ Monte Carlo Seeds)

### 1. Six-Way Leave-One-Out Knockout Ablation (`3GPP FR2 28 GHz`, $\mu = 2$, `100 MHz = 132 RB`, `250.0 µs` Slot)
Evaluated across **`N = 50` independent Monte Carlo seeds** (`1,600` consecutive $\mu = 2$ slots = `400.0 ms` per run, exact ITU-R P.526-15 oriented 3D delivery-van diffraction, real 3GPP TR 38.901 `TDL-D`/`TDL-C` OFDM + Gray-QAM RBIR + layered 5G QC-LDPC, live 4-cell Rel-19 bistatic `Kovara` 16-slot CPIs, real Linux `UnixStream` IPC for `w/o Apsidal`, and actual 10-class trained `Split-ResNet-18` `32 KiB` & `Split-ViT-Tiny` `24 KiB` heads under a `5.0 ms` Physical-AI deadline). Reference CSV: [`samples/sample_6way_ablation.csv`](samples/sample_6way_ablation.csv).

| Configuration | Host CPU P50 | GPU TRT P50 | Total Slot P50 (`95% CI`) | `250 µs` Hit | Raw PHY NLoS BLER | Deadline-Aware `SER_eff` (`95% CI`) | Service Outage | `Split-ResNet-18` DL Acc (`95% CI`) | `Split-ViT-Tiny` DL Acc (`95% CI`) | Delivery P99 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full TESSERON (All 6 Engines)** | **`36.21 µs`** | `126.80 µs` | **`162.67 µs`** `[162.58, 162.75]` | **`99.58%`** | **`1.18%`** | **`2.19%`** `[1.69, 2.70]` | **`79.34 ms`** | **`84.13%`** `[83.31, 84.96]` | **`85.29%`** `[84.51, 86.09]` | **`0.78 ms`** |
| `w/o Kovara` *(Reactive 3GPP BFR)* | `34.45 µs` | `126.80 µs` | `161.07 µs` `[160.96, 161.23]` | `99.78%` | `7.30%` | `7.75%` `[7.62, 7.95]` | `134.33 ms` | `79.60%` `[78.97, 80.29]` | `81.32%` `[80.87, 81.77]` | `0.54 ms` |
| `w/o Kymara` *(Static LoS PHY)* | `24.07 µs` | `104.20 µs` | `128.27 µs` `[128.09, 128.47]` | `99.87%` | `97.49%` | `98.86%` `[98.76, 98.94]` | `396.25 ms` | `11.26%` `[11.08, 11.45]` | `11.38%` `[11.23, 11.54]` | `0.54 ms` |
| `w/o Apsidal` *(Linux `UnixStream` IPC)* | **`232.64 µs`** | `126.80 µs` | **`355.96 µs`** `[342.44, 375.28]` | **`0.06%`** | `1.19%` | **`100.00%`** `[100.0, 100.0]` | **`400.00 ms`** | **`0.00%`** `[0.00, 0.00]` | **`0.00%`** `[0.00, 0.00]` | **`80.86 ms`** |
| `w/o Oktara` *(Unpruned Reliable ARQ)* | `34.53 µs` | `126.80 µs` | `161.29 µs` `[161.24, 161.34]` | `99.88%` | `1.18%` | `1.44%` `[1.09, 1.79]` | **`186.47 ms`** | `70.22%` `[67.43, 72.93]` | `70.56%` `[67.55, 73.56]` | **`114.69 ms`** |
| `w/o Collima` *(Uncalibrated EM Twin)* | `35.07 µs` | `126.80 µs` | `161.33 µs` `[161.26, 161.42]` | `99.75%` | **`38.21%`** | **`46.23%`** `[45.98, 46.48]` | `212.03 ms` | `44.39%` `[43.65, 45.15]` | `46.43%` `[45.75, 47.11]` | `0.60 ms` |

> **Scope Transparency:** `Host CPU P50` is measured live via `CLOCK_MONOTONIC` TAI on the host workstation (`36.21 µs` for `Full TESSERON`, `232.64 µs` for real OS `UnixStream` IPC in `w/o Apsidal`), cleanly separated from the `GPU TRT P50` stage (`126.80 µs` / `104.20 µs` FP16 neural receiver execution). `w/o Apsidal` proves the exact **Small Cell Forum 5G FAPI P7** failure mode: even with `1.19%` offline PHY BLER, exceeding the `250.0 µs` slot deadline (`0.06%` hit rate) causes `100%` effective slot error and `0.00%` deadline-valid perception.

### 2. Velocity Operating Envelope (`5..25 m/s`) & Multi-UE Host DU+UPF Scaling (`1..32 UEs`)
Reference CSVs: [`samples/sample_velocity_sweep.csv`](samples/sample_velocity_sweep.csv) and [`samples/sample_multi_ue_scaling.csv`](samples/sample_multi_ue_scaling.csv).

| Blocker Speed (`T_SRS = 125 µs`, `v_max = ±21.4 m/s`) | Full TESSERON `SER_eff` / ResNet-18 Acc | `w/o Kovara` `SER_eff` / ResNet-18 Acc | | Active UEs/Cell | Host DU+UPF P50 / P99 | Amortized / UE | FAPI `< 250 µs` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `5.0 m/s` *(MTI notch boundary)* | `10.53%` / `77.69%` | `6.17%` / `82.24%` | | **`1` UE** | `0.94 µs` / `27.39 µs` | `0.94 µs` | **PASS** |
| **`10.0 m/s`** | **`4.39%` / `83.82%`** | `7.21%` / `79.17%` | | **`4` UEs** | `5.66 µs` / `54.87 µs` | `1.41 µs` | **PASS** |
| **`15.0 m/s`** | **`2.59%` / `84.44%`** | `7.56%` / `80.35%` | | **`8` UEs** | `13.06 µs` / `65.57 µs` | `1.63 µs` | **PASS** |
| **`20.0 m/s`** | **`2.63%` / `84.88%`** | `8.77%` / `79.73%` | | **`16` UEs** | `42.04 µs` / `136.70 µs` | `2.63 µs` | **PASS** |
| **`25.0 m/s`** *(super-Nyquist)* | **`2.18%` / `83.57%`** | `11.21%` / `76.43%` | | **`32` UEs** | **`87.54 µs` / `214.85 µs`** | **`2.74 µs`** | **PASS** |

### 3. Formal Safety, Security & O-RAN E3 Verification Gates

| Verification Gate | Command / Crate | Verified Outcome |
| :--- | :--- | :--- |
| **Miri Tree Borrows (`-Zmiri-preemption-rate=0.05`)** | `zevrik-fabric`, `zevrik-e3`, `kymara-phy` MPMC ring | **`10 / 10` PASS — `0` UB, `0` data races** |
| **Loom Exhaustive Weak-Memory Model Checker** | `RUSTFLAGS="--cfg loom" cargo test -p zevrik-fabric` | **`3 / 3` PASS — `0` torn reads / ABA races** |
| **Compile-Time Affine DMA Typestate Proofs** | `crates/kymara-phy/src/lib.rs` (`rustdoc`) | **`5 / 5` `compile_fail` proofs enforced by `rustc`** |
| **Adversarial 5-Vector Wasm Rogue Containment** | `crates/apsidal-du/tests/rogue_fault_storm_containment.rs` | **`200 / 200` trapped (`InfLoop`, `OOB`, `OOM`, `StackOverflow`, `HostcallSpoof`), `0` RT allocs** |
| **Dual-Plane N3 GTP-U/PFCP + N6 mTLS QUIC 9221** | `crates/oktara-upf/tests/` | **`100%` ACL enforcement, `0` allocs, INT8 R-D + 0-RTT XOR parity verified** |
| **O-RAN E3 `v1.1.0` 4-Cell `.e3trace` Replay** | [`samples/sample_aerial_e3_ota_replay.csv`](samples/sample_aerial_e3_ota_replay.csv) | **`3.82 µs` P50** ingest-to-grant, `0` ring overwrites, `32 / 32` moving targets tracked |
| **Zero-Day Supply-Chain Audit & SPDX 2.3 SBOM** | `rustsec/audit-check@v2` + [`docs/security/sbom.spdx.json`](docs/security/sbom.spdx.json) | **`0` CVEs across `186` locked crates (`Wasmtime 51.0.2`), `4/4` `#![forbid(unsafe_code)]` crates** |

---

## Repository Layout

```text
TESSERON/
├── Cargo.toml                                    # Unified Rust workspace (clippy::undocumented_unsafe_blocks = "deny")
├── SECURITY.md                                   # Formal memory-model audit & Zero-Day CVE hardening ledger
├── .github/workflows/ci.yml                      # 4-job CI: workspace + Loom + Miri Tree Borrows + RustSec audit
├── assets/
│   ├── tesseron_banner.svg                       # Project header banner (NVIDIA palette)
│   └── tesseron_architecture.svg                 # 6-engine closed-loop schematic (v2.0.0)
├── crates/
│   ├── zevrik-fabric/                            # Boehm-fenced 64B atomic seqlock, capability slab arena, TAI clock
│   ├── zevrik-e3/                                # All-atomic NVIDIA Aerial E3 SharedMemoryHeader v1.1.0 SHM ring
│   ├── kymara-phy/                               # Affine DMA + Vyukov MPMC + eCPRI BFP9 + Gray-QAM RBIR + QC-LDPC
│   ├── kovara-sdf/                               # #![forbid(unsafe_code)] NaN sanitizer, OFDM IFFT, Rel-19 3D ISAC, P.526-15
│   ├── apsidal-sdk/                              # #![no_std] wasm32::v128 SIMD128 guest + integer Q10 TS 38.214 TBS
│   ├── apsidal-du/                               # Wasmtime 51.0.2 AOT pool, 64 KiB stack cap, checked_add guard, 5-attack tests
│   ├── oktara-upf/                               # #![forbid(unsafe_code)] N3 GTP-U/PFCP + INT8 R-D + N6 mTLS QUIC 9221 + XOR
│   ├── collima-twin/                             # #![forbid(unsafe_code)] ITU-R P.2040-3 EM calibrator & 0-drop RCU coordinator
│   └── tesseron-bench/                           # #![forbid(unsafe_code)] 50-seed Monte Carlo HIL, velocity, multi-UE, .e3trace
├── python/                                       # Sionna 2.2.1 / PyTorch TensorRT FP16 exporters & DTIL RT forge
├── notebooks/tesseron_colab_l4_a100_hil.ipynb    # Turnkey Google Colab L4 / A100 GPU HIL & NVIDIA DevTools runner
├── samples/                                      # Official 50-seed reference CSVs & Collima calibration JSON
├── scripts/
│   ├── generate_tesseron_figures.py              # Zero-dependency publication vector SVG figure generator
│   └── generate_sbom_and_audit.py                # Live Cargo.lock SPDX 2.3 SBOM & CVE auditor
├── paper/tesseron_shell_template.tex             # Venue-neutral structural LaTeX shell (full paper stored privately on Drive)
└── docs/
    ├── ARCHITECTURE.md                           # Binary ABIs, Dual-Plane N3/N6 contracts & verification proofs
    ├── REPRODUCIBILITY.md                        # Local deterministic, Miri/Loom & Colab L4/A100 GPU reproduction guide
    ├── DRIVE_AND_ENGINE_INDEX.md                 # Six-engine roster & Google Drive storage lake index
    ├── MASTER_BLUEPRINT.md                       # Research thesis & architectural roadmap
    ├── evidence/                                 # NVIDIA DevTools A100 hardware attestations & proof card SVG
    ├── security/sbom.spdx.json                   # Machine-readable SPDX 2.3 Software Bill of Materials
    └── legacy_dossiers/                          # Companion dossiers for BorrowPHY, Ferricage, GlintSDF & PithRoute
```

---

## Quickstart & Full Verification

Full local, formal-verification, and NVIDIA L4/A100 Colab instructions are in **[`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md)**.

```bash
# 1. Formatting, zero-warning Clippy & SPDX 2.3 SBOM / CVE audit
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
python3 scripts/generate_sbom_and_audit.py

# 2. Full release LTO verification suite (unit tests + 5 compile_fail DMA proofs + 8 zero-alloc gates)
cargo test --workspace --release -- --nocapture

# 3. Formal weak-memory (Loom) & aliasing/data-race (Miri Tree Borrows) verification
RUSTFLAGS="--cfg loom" cargo test -p zevrik-fabric --test loom_seqlock_and_arena --release
MIRIFLAGS="-Zmiri-tree-borrows -Zmiri-preemption-rate=0.05" \
  cargo +nightly miri test -p zevrik-fabric -p zevrik-e3
MIRIFLAGS="-Zmiri-tree-borrows -Zmiri-preemption-rate=0.05" \
  cargo +nightly miri test -p kymara-phy --test kymara_pipeline_and_zevrik kymara_mpmc_slot_pool_and_ecpri_bfp9_are_miri_sound

# 4. Run 50-seed FR2 mu=2 6-way ablation, velocity/multi-UE sweeps, .e3trace replay & SVG plots
cargo run --release -p tesseron-bench --bin run_tesseron_ablation -- /tmp/tesseron_v2_benchmarks 50
python3 scripts/generate_tesseron_figures.py --in-dir /tmp/tesseron_v2_benchmarks --out-dir /tmp/tesseron_v2_benchmarks
```

To execute **NVIDIA Sionna 2.2.1 + TensorRT 11.5 FP16 + Nsight Systems (`nsys`)** Hardware-in-the-Loop runs on **Google Colab (L4 / A100)** synced to Google Drive, open **[`notebooks/tesseron_colab_l4_a100_hil.ipynb`](notebooks/tesseron_colab_l4_a100_hil.ipynb)**.
