# Ferricage — NVIDIA Sionna Offline Physics & QAT INT8 Training Pipeline

## 1. Scripts in `sionna_env/`

| File | Purpose |
| :--- | :--- |
| `sionna_env/generate_traces.py` | Generates 3GPP TR 38.901 `CDL-A/B/C` and `TDL-A/C` fading channel traces using **NVIDIA Sionna 1.x** (`sionna.phy.channel.tr38901`, with Sionna 0.19 and pure-Python 3GPP fallback). Exports packed binary `.bin` files (`TraceHeader` 32 B + `SlotTelemetry` 64 B/record). |
| `sionna_env/train_qat_mlp.py` | Trains the `8 -> 16 -> 16 -> 29` ReLU MLP using momentum SGD (`mu = 0.85`) with **asymmetric BLER-safe soft targets** (`75%` optimal MCS, `25%` `MCS - 1` to avoid the 3GPP NR LDPC BLER cliff), quantizes to bit-exact Q7 INT8 (`>> 8`, `>> 9` shifts), evaluates held-out goodput/BLER, and emits `crates/ferricage-dapp-sdk/src/weights.rs`. |
| `sionna_env/train_policy.py` | Evaluates 3GPP CQI+OLLA (closed-loop `+0.05 / -0.45 dB` targeting 10% BLER), Sionna FP32 Teacher, and Ferricage Q7 INT8 policy across any `.bin` trace file. |
| `sionna_env/colab_sionna_traces.ipynb` | One-click Google Colab+ GPU notebook (L4 / A100) that installs `h5py<3.15.0` + `sionna`, generates all 3 regimes (1.6M UE-slots), trains the QAT INT8 MLP, and saves everything to Google Drive. |

---

## 2. Google Drive Persistent Artifacts (`MyDrive/Ferricage/`)

| Resource | Google Drive File / Folder ID | Size / Description |
| :--- | :--- | :--- |
| **Root Folder `Ferricage/`** | `1MbTFfvZ9eRxbeh-nt47QJd3VW5d0l8kz` | `datasets/`, `checkpoints/`, `benchmarks/`, `notebooks/`, `paper/` |
| `datasets/sionna_cdl_a_fr1_50k.bin` | `1mVkgIfWXSMv2unQlJwjZmFwgr6ISWmSn` | `24.4 MB` — 400k NVIDIA L4 Sionna FR1 3.5 GHz CDL-A records |
| `datasets/sionna_cdl_c_fr2_100k.bin` | `1HC9xAccssUIkZw8gUudJA8EB6Ywy7vsp` | `48.8 MB` — 800k NVIDIA L4 Sionna FR2 28 GHz CDL-C records |
| `datasets/sionna_tdl_a_highdoppler_50k.bin` | `1s2aXYOMyd9UWfyrrRsVKfaMiV8XVF7eH` | `24.4 MB` — 400k NVIDIA L4 Sionna FR2 28 GHz high-Doppler TDL-A records |
| `checkpoints/sionna_trained_weights.rs` | `1ugsUfa-GAamqOHkerijb1YH_1ij0SEVH` | `7.2 KB` — Trained Q7 INT8 weights (already synced to `crates/ferricage-dapp-sdk/src/weights.rs`) |
| `notebooks/colab_sionna_traces.ipynb` | `1Zw5grxN5nu5Km3j4UMY6zSFmSYngZKoK` | Executed NVIDIA L4 GPU Colab+ notebook |

---

## 3. Re-Generating or Retraining for TESSERON

To generate custom traces (e.g., matching **BorrowPHY** / **GlintSDF** / **PithRoute** channel configurations):
```bash
# Example: 100k slots, 8 UEs, FR2 28 GHz CDL-C, 500 us TTI
python3 sionna_env/generate_traces.py \
  --slots 100000 --ues 8 --tti-us 500 \
  --channel-model CDL-C --carrier-ghz 28.0 --ue-speed-mps 15.0 \
  --out-trace sionna_env/traces/custom_cdl_c.bin

# Retrain QAT INT8 MLP and auto-overwrite Rust guest weights
python3 sionna_env/train_qat_mlp.py \
  --trace sionna_env/traces/custom_cdl_c.bin \
  --train-samples 20000 --epochs 40 \
  --out-weights-rs crates/ferricage-dapp-sdk/src/weights.rs

# Recompile #![no_std] Wasm guest binary
cargo build -p ferricage-dapp-sdk --target wasm32-unknown-unknown --release
```
