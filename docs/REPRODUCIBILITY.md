# TESSERON — Deterministic & GPU Reproducibility Guide

TESSERON is engineered so every safety proof, latency microbenchmark, 6-way knockout ablation table, NVIDIA Aerial E3 `v1.1.0` OTA replay, and vector SVG figure can be reproduced deterministically on **any x86_64/aarch64 Linux workstation** (via the built-in physics-calibrated `mock-hw` backend) as well as on **NVIDIA L4 (`sm_89`) / A100 (`sm_80`) GPU runtimes** (via Google Colab and NVIDIA Sionna `2.2.1` + TensorRT FP16).

---

## 1. Local Deterministic Reproduction (No GPU Required)

### Prerequisites
- Rust `1.75+` (`rustup default stable`)
- Python `3.10+` (zero third-party Python packages required for SVG figure generation)

### Step-by-Step Commands

```bash
# 1. Verify formatting & zero-warning Clippy gate (enforces undocumented_unsafe_blocks = "deny")
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings

# 2. Execute all unit tests, 5 compile_fail DMA doctests, and 8 CountingAllocator zero-alloc proofs
cargo test --workspace --release -- --nocapture

# 3. Run the 4-cell 28 GHz Munich truck Fresnel blockage 6-way knockout ablation & Aerial E3 OTA replay
cargo run --release -p tesseron-bench --bin run_tesseron_ablation -- /tmp/tesseron_benchmarks

# 4. Generate all 4 vector SVG figures from the fresh CSV outputs
python3 scripts/generate_tesseron_figures.py \
  --in-dir /tmp/tesseron_benchmarks \
  --out-dir /tmp/tesseron_benchmarks
```

Compare your generated `/tmp/tesseron_benchmarks/tesseron_6way_ablation.csv` and `tesseron_aerial_e3_ota_replay.csv` directly against [`samples/sample_6way_ablation.csv`](../samples/sample_6way_ablation.csv) and [`samples/sample_aerial_e3_ota_replay.csv`](../samples/sample_aerial_e3_ota_replay.csv).

---

## 2. Google Colab L4 / A100 GPU Hardware-in-the-Loop Reproduction

Open [`notebooks/tesseron_colab_l4_a100_hil.ipynb`](../notebooks/tesseron_colab_l4_a100_hil.ipynb) in Google Colab with an **L4** or **A100** GPU runtime selected:

1. **Google Drive Storage Lake Mount**: Mounts `/content/drive/MyDrive/TESSERON/` and configures `sccache` inside `TESSERON/build_cache/` so subsequent Rust `--release` LTO builds complete in `< 15 s`.
2. **`Kymara` Multi-Profile FP16 Engine Export**: Runs `python/kymara_models/export_kymara_bank.py` to export BatchNorm-folded `LoS-Shallow`, `NLoS-DeepRx`, and `HighDoppler-DeepRx` ONNX / TensorRT FP16 plans into `TESSERON/engines/`.
3. **`Kovara` 3D Multi-Static ISAC Scene Generation**: Runs `python/kovara_isac/generate_sionna22_isac.py` to generate 4-cell 28 GHz multi-target range-Doppler trajectories into `TESSERON/datasets/`.
4. **`Collima` Sionna RT 2.2.1 EM & HARQ-IR Calibration**: Runs `python/collima_rt/dtil_sionna22_forge.py --mode sionna-rt-gpu` to calibrate ITU-R P.2040-3 complex permittivity parameters and export the RCU bundle snapshot to `TESSERON/scenes_and_ota/`.
5. **Full Rust Release LTO Benchmark & Plot Sync**: Executes `tesseron-bench`, regenerates all vector `.svg` plots, and archives CSVs and figures to `TESSERON/benchmarks/`.

---

## 3. Rebuilding the `#![no_std]` WebAssembly SIMD128 Reflex Guest (`Apsidal`)

`crates/apsidal-du` embeds a pre-verified `4.1 KiB` `wasm32::v128` guest binary so `cargo test` works out of the box without requiring cross-targets. To recompile the `#![no_std]` SIMD128 guest from source:

```bash
rustup target add wasm32-unknown-unknown
RUSTFLAGS="-C target-feature=+simd128" \
  cargo build --release --target wasm32-unknown-unknown -p apsidal-sdk
```
