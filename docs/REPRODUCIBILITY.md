# TESSERON v2.0.0 — Deterministic, Formal-Verification & NVIDIA GPU Reproducibility Guide

TESSERON `v2.0.0` is engineered so every formal memory-model proof (`Miri`, `Loom`), compile-time DMA typestate check, zero-allocation gate, zero-CVE supply-chain audit, 50-seed FR2 $\mu=2$ Monte Carlo 6-way knockout ablation, velocity/multi-UE sweep, `.e3trace` replay, and vector SVG figure reproduces deterministically on **any x86_64/aarch64 Linux machine**, as well as on **NVIDIA L4 (`sm_89`) / A100 (`sm_80`) GPU runtimes** via Google Colab (`CUDA 13.0`, `TensorRT 11.5 FP16`, `Nsight Systems 2025.3`, `NVIDIA Sionna 2.2.1`).

---

## 1. Local Deterministic & Formal Verification Suite (No GPU Required)

### Prerequisites
- Rust `1.75+` (`rustup default stable`) + nightly with Miri (`rustup toolchain install nightly --component miri`)
- Python `3.10+` (zero external Python dependencies required for SVG figures or SPDX SBOM audit)

### Step-by-Step Commands

```bash
# 1. Formatting, strict zero-warning Clippy & live Cargo.lock SPDX 2.3 SBOM / CVE audit
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
python3 scripts/generate_sbom_and_audit.py

# 2. Full release LTO verification suite (unit tests + 5 compile_fail DMA proofs + 8 zero-alloc gates + 5-vector rogue tests)
cargo test --workspace --release -- --nocapture

# 3. Exhaustive weak-memory model checking (Loom) on Zevrik Boehm seqlock & capability arena
RUSTFLAGS="--cfg loom" cargo test -p zevrik-fabric --test loom_seqlock_and_arena --release

# 4. Aliasing & data-race verification (Miri Tree Borrows + preemption) across Zevrik, Aerial E3 & Kymara MPMC ring
MIRIFLAGS="-Zmiri-tree-borrows -Zmiri-preemption-rate=0.05" \
  cargo +nightly miri test -p zevrik-fabric -p zevrik-e3
MIRIFLAGS="-Zmiri-tree-borrows -Zmiri-preemption-rate=0.05" \
  cargo +nightly miri test -p kymara-phy --test kymara_pipeline_and_zevrik kymara_mpmc_slot_pool_and_ecpri_bfp9_are_miri_sound

# 5. Official 50-seed FR2 mu=2 (132 RB) 6-way knockout ablation, velocity sweep (5..25 m/s), multi-UE (1..32) & .e3trace replay
cargo run --release -p tesseron-bench --bin run_tesseron_ablation -- /tmp/tesseron_v2_benchmarks 50

# 6. Render all 4 publication vector SVG figures from live CSV outputs
python3 scripts/generate_tesseron_figures.py \
  --in-dir /tmp/tesseron_v2_benchmarks \
  --out-dir /tmp/tesseron_v2_benchmarks
```

Compare generated CSVs directly against [`samples/sample_6way_ablation.csv`](../samples/sample_6way_ablation.csv), [`samples/sample_velocity_sweep.csv`](../samples/sample_velocity_sweep.csv), [`samples/sample_multi_ue_scaling.csv`](../samples/sample_multi_ue_scaling.csv), and [`samples/sample_aerial_e3_ota_replay.csv`](../samples/sample_aerial_e3_ota_replay.csv).

---

## 2. NVIDIA L4 / A100 GPU Hardware-in-the-Loop & DevTools Capture (Google Colab)

Open [`notebooks/tesseron_colab_l4_a100_hil.ipynb`](../notebooks/tesseron_colab_l4_a100_hil.ipynb) in Google Colab with an **L4** or **A100** GPU runtime:

1. **Google Drive Lake Mount & `sccache`**: Mounts `/content/drive/MyDrive/TESSERON/` with warm `sccache` inside `TESSERON/build_cache/`.
2. **NVIDIA DevTools Attestation**: Captures verbatim `nvidia-smi`, `nvcc --version`, `trtexec --version`, `nsys --version`, and `ncu --version` logs matching [`docs/evidence/NVIDIA_DEVTOOLS_EVIDENCE.md`](evidence/NVIDIA_DEVTOOLS_EVIDENCE.md).
3. **Sionna 2.2.1 + TensorRT 11.5 FP16 Export & Profiling**: Exports `Kymara` (`6/51/132/273 RB`), generates `Kovara` 4-cell 28 GHz multi-static trajectories, calibrates `Collima` ITU-R P.2040-3 EM materials (`RCSSolver`), and archives Nsight Systems (`.nsys-rep`) + benchmark CSVs to `TESSERON/benchmarks/`.

---

## 3. Rebuilding the `#![no_std]` WebAssembly SIMD128 Reflex Guest (`Apsidal`)

`crates/apsidal-du` embeds the pre-verified `wasm32::v128` guest binary so `cargo test` works out of the box. To recompile from source:

```bash
rustup target add wasm32-unknown-unknown
RUSTFLAGS="-C target-feature=+simd128" \
  cargo build --release --target wasm32-unknown-unknown -p apsidal-sdk
```
