# GlintSDF — Reproducibility & CLI Runbook

## 1. Clone, Build & Run All Proof Tests
```bash
git clone https://github.com/DuhItzAniket/GlintSDF.git
cd GlintSDF

# Runs 10 unit + integration tests including:
#   - zero_alloc_dsp::range_doppler_hot_loop_performs_zero_heap_allocations
#   - cleave_sdf::ingress::tests::comm_latency_stays_flat_under_sensing_spike
#   - weft_sdf::fusion::tests::gauss_newton_trilateration_recovers_exact_2d_pos_and_velocity
#   - glint_exposure::tests::broadcast_sink_delivers_stamped_alerts_non_blocking
cargo test --workspace
cargo build --workspace --release
```

## 2. Generate 3D Sionna RT (or Synthetic) Multi-Cell CIR Traces
```bash
# GPU / Colab+ with `sionna-rt` + `mitsuba` (Sionna RT 1.x/2.x PathSolver):
python3 sionna_rt_gen/generate_isac_scene.py \
  --mode sionna --cells 4 --cpis 240 \
  --out sionna_rt_gen/traces/munich_sionna_4cell.bin

# CPU-only synthetic Doppler fallback:
python3 sionna_rt_gen/generate_isac_scene.py \
  --mode synthetic --cells 4 --cpis 240 \
  --out sionna_rt_gen/traces/munich_isac_4cell.bin
```
- **Direct Colab+ GPU Notebook**: https://colab.research.google.com/drive/1xbGtdTUEFOJAttfAAl70f5OynmflcNSg

## 3. Train & Verify Range-Invariant `DopplerNet` ONNX Model
```bash
python3 sionna_rt_gen/train_export_onnx.py \
  --trace sionna_rt_gen/traces/munich_sionna_4cell.bin \
  --out sionna_rt_gen/models/range_doppler_cnn.onnx \
  --epochs 600
```

## 4. Run `glint-bench` (1–16 Cell Scaling, Live ORT, Comm Isolation & RSS Stress Test)
```bash
ORT_LIB=$(python3 -c "import onnxruntime, pathlib; print(next(pathlib.Path(onnxruntime.__file__).parent.glob('capi/libonnxruntime.so*')))")

# GlintSDF (CFAR) + Rust MutexBaseline + Comm-Plane Spike Sweep
./target/release/glint-bench \
  --cells 1,2,4,8,16 \
  --trace sionna_rt_gen/traces/munich_sionna_4cell.bin \
  --comm-spike-sweep \
  --json-out /tmp/sionna_rust_cfar.json \
  --comm-json-out /tmp/sionna_comm_isolation.json

# GlintSDF with Live ONNX Runtime (`ort`)
ORT_DYLIB_PATH="$ORT_LIB" ./target/release/glint-bench \
  --cells 1,2,4,8,16 \
  --trace sionna_rt_gen/traces/munich_sionna_4cell.bin \
  --onnx-model sionna_rt_gen/models/range_doppler_cnn.onnx \
  --json-out /tmp/sionna_rust_ort.json

# 15-Second Sustained RSS & Latency Stability Stress Test (4 Cells)
./target/release/glint-bench \
  --stress-secs 15 --stress-cells 4 \
  --trace sionna_rt_gen/traces/munich_sionna_4cell.bin \
  --stress-json-out /tmp/sionna_rust_cfar_stress.json

ORT_DYLIB_PATH="$ORT_LIB" ./target/release/glint-bench \
  --stress-secs 15 --stress-cells 4 \
  --trace sionna_rt_gen/traces/munich_sionna_4cell.bin \
  --onnx-model sionna_rt_gen/models/range_doppler_cnn.onnx \
  --stress-json-out /tmp/sionna_rust_stress.json
```

## 5. Run Go & Python Baselines + Plot All 5 Figures
```bash
# Go 1.24 (GC) Baseline
(cd baselines/go_sdf_baseline && \
  go run . --cells 1,2,4,8,16 --trace ../../sionna_rt_gen/traces/munich_sionna_4cell.bin --json-out /tmp/sionna_go_scaling.json && \
  go run . --stress-secs 15 --stress-cells 4 --trace ../../sionna_rt_gen/traces/munich_sionna_4cell.bin --stress-json-out /tmp/sionna_go_stress.json)

# Python (Queue + NumPy + ONNX Runtime) Baseline
python3 baselines/python_sdf_baseline.py --cells 1,2,4,8,16 --trace sionna_rt_gen/traces/munich_sionna_4cell.bin --onnx-model sionna_rt_gen/models/range_doppler_cnn.onnx --json-out /tmp/sionna_python_scaling.json
python3 baselines/python_sdf_baseline.py --stress-secs 15 --stress-cells 4 --trace sionna_rt_gen/traces/munich_sionna_4cell.bin --onnx-model sionna_rt_gen/models/range_doppler_cnn.onnx --stress-json-out /tmp/sionna_python_stress.json

# Plot Figures 1-5 (PNG + PDF)
python3 scripts/plot_paper_figures.py \
  --rust-cfar /tmp/sionna_rust_cfar.json \
  --rust-ort /tmp/sionna_rust_ort.json \
  --go-base /tmp/sionna_go_scaling.json \
  --python-base /tmp/sionna_python_scaling.json \
  --comm-sweep /tmp/sionna_comm_isolation.json \
  --rust-cfar-stress /tmp/sionna_rust_cfar_stress.json \
  --rust-stress /tmp/sionna_rust_stress.json \
  --go-stress /tmp/sionna_go_stress.json \
  --python-stress /tmp/sionna_python_stress.json \
  --trace sionna_rt_gen/traces/munich_sionna_4cell.bin \
  --out-dir paper_figures
```

## 6. Run the Live 3GPP Sensing Exposure Microservice (`glint-sdf-server`)
```bash
./target/release/glint-sdf-server \
  --bind 0.0.0.0:8080 \
  --cells 4 \
  --onnx-model sionna_rt_gen/models/range_doppler_cnn.onnx
```
- Liveness: `GET http://localhost:8080/health`
- Telemetry: `GET http://localhost:8080/v1/telemetry`
- Live Filtered Spatial Alerts: `WS ws://localhost:8080/v1/ws/alerts?max_range_m=15&min_confidence=0.7`
