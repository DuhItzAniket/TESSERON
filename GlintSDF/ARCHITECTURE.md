# GlintSDF — System Architecture & Invariants

## 1. End-to-End Pipeline Topology

```mermaid
flowchart LR
    RF["6G ISAC Multi-Cell RF Stream<br/>(Mixed Comm + 28 GHz CIR Pilot Echoes)"] --> CS["CleaveSDF IngressSplitter<br/>(Lock-Free, Zero-Alloc)"]

    CS -->|"rtrb SPSC Ring<br/>(Wait-Free)"| COMM["Live 6G User-Plane<br/>Communication Path"]
    CS -->|"Bounded Lock-Free Queue<br/>(Drop-Oldest Overflow)"| DSP["CleaveSDF DSP Workers<br/>(1 Thread / Cell, Optional Core Pin)<br/>Zero-Alloc 2D rustfft + Clutter EMA"]

    DSP -->|"DelayDopplerMap #[repr(C)]<br/>(t_rf_ingress_ns, t_cleave_done_ns)"| INF["WeftSDF Inference Engine<br/>(ort ONNX DopplerNet or CA-CFAR)"]
    INF --> FUSE["MultiCellCorrelator<br/>(Per-CPI Epoch Coalescing +<br/>8-Iter Damped 2D Gauss-Newton Trilateration +<br/>2D Doppler Velocity Weighted LS)"]
    FUSE --> TRACK["SpatialTrackTable<br/>(Fixed 64-Slot Single-Writer<br/>Alpha-Beta Kinematic Filter)"]

    TRACK -->|"Non-Blocking broadcast::Sender"| WS["glint-exposure (axum)<br/>GET /health · GET /v1/telemetry<br/>WS /v1/ws/alerts"]
    TRACK -->|"Zero-Copy #[repr(C)] Bytes"| UDP["UdpAlertSink / gRPC<br/>(proto/glint_sdf.proto)"]
```

---

## 2. Rust Workspace Crate Breakdown

| Crate | Path in `DuhItzAniket/GlintSDF` | Responsibility | Key Dependencies |
| :--- | :--- | :--- | :--- |
| **`glint-proto`** | `crates/glint-proto/` | Zero-copy `#[repr(C)]` wire/ring frame types (`RadioFrame`, `CirEcho`, `DelayDopplerMap`, `SpatialAlert`, `StageTimestamps`, `TraceFileHeader`, `GroundTruthLabel`), monotonic `quanta` nanosecond clock, and `proto/glint_sdf.proto`. | `quanta`, `serde` |
| **`cleave-sdf`** | `crates/cleave-sdf/` | Lock-free mixed-traffic `IngressSplitter` (`rtrb` SPSC comm ring + drop-oldest bounded sensing channel), zero-allocation `RangeDopplerProcessor` (EMA clutter subtraction + Hann window + 2D `rustfft`), and multi-cell `CleavePipeline` with `core_affinity` pinning. | `glint-proto`, `rtrb`, `crossbeam-channel`, `rustfft`, `num-complex`, `core_affinity` |
| **`weft-sdf`** | `crates/weft-sdf/` | `SensingInferenceEngine` trait with live `OrtInferenceEngine` (`ort` 2.0.0-rc.15 `load-dynamic`) and `CfarHeuristicEngine` fallback; `MultiCellCorrelator` (2D Gauss-Newton trilateration + 2D Doppler velocity LS); fixed 64-slot `SpatialTrackTable`; `ChannelAlertSink` / `UdpAlertSink`; `WeftEngine` worker. | `glint-proto`, `crossbeam-channel`, `core_affinity`, `ort`, `thiserror`, `tracing` |
| **`glint-exposure`** | `crates/glint-exposure/` | 3GPP-style async Sensing Exposure API (`axum` 0.8 + `tokio`) bridging real-time `WeftEngine` via non-blocking `BroadcastAlertSink` to WebSocket subscribers with query filtering (`max_range_m`, `min_confidence`) and `/v1/telemetry`. Ships runnable `glint-sdf-server` binary. | `glint-proto`, `cleave-sdf`, `weft-sdf`, `tokio`, `axum`, `serde_json`, `clap` |
| **`glint-bench`** | `crates/glint-bench/` | Multi-cell trace replayer & load generator (`1..N` cells), `hdrhistogram` stage-by-stage latency profiler, wireless KPIs (Precision/Recall/F1, 2D Pos/Range/Velocity RMSE), `1x..25x` comm-isolation sweep, `/proc/self/statm` RSS stability stress test, and locked `Arc<Mutex<VecDeque>>` baseline. | `glint-proto`, `cleave-sdf`, `weft-sdf`, `hdrhistogram`, `clap`, `serde_json` |

---

## 3. Strict Systems & Research Invariants

### Invariant I1 — Communication-Plane Isolation & Drop-Oldest Backpressure
- **Communication path**: Uses a bounded wait-free SPSC ring (`rtrb::RingBuffer<RadioFrame>`). No locks, no heap allocations, no head-of-line blocking behind sensing frames.
- **Sensing path**: Uses a bounded lock-free `crossbeam_channel` paired with an eviction handle (`sensing_evict_rx`). On `TrySendError::Full`, `IngressSplitter::ingest` pops and discards the **oldest** stale CIR echo and enqueues the freshest echo. The same drop-oldest policy applies between `CleavePipeline` DSP workers and `WeftEngine`.
- **Proof**: Unit test `cleave_sdf::ingress::tests::comm_latency_stays_flat_under_sensing_spike` and `glint-bench --comm-spike-sweep`.

### Invariant I2 — Zero Heap Allocations in Baseband DSP Hot Loop
- `RangeDopplerProcessor::new` pre-allocates the forward/inverse `rustfft` plans, FFT scratch `Vec<Complex<f32>>`, Hann windows (`range_window`, `doppler_window`), `cpi_buffer`, `work_matrix`, `doppler_col`, and `clutter_ema` once per cell worker thread.
- Calling `ingest_echo` + `process_cpi` writes directly into a reused `DelayDopplerMap` buffer with **0 dynamic heap allocations**.
- **Proof**: Integration test `crates/cleave-sdf/tests/zero_alloc_dsp.rs` overrides `#[global_allocator]` with an atomic counter and asserts `ALLOC_COUNT == 0` across 50 consecutive CPIs (1,600 OFDM symbols).

### Invariant I3 — End-to-End 4-Stage Nanosecond Provenance
Every `SpatialAlert` carries `StageTimestamps` stamped by a single process-wide monotonic `quanta::Clock`:
1. `t_rf_ingress_ns`: Arrival of triggering RF echo at `CleaveSDF`.
2. `t_cleave_done_ns`: Completion of 2D Range-Doppler FFT & clutter removal.
3. `t_weft_infer_done_ns`: Completion of AI inference, multi-cell fusion & track update.
4. `t_alert_emit_ns`: Emission into `AlertSink` (Channel / UDP / WebSocket Broadcast).

### Invariant I4 — Non-Blocking External Exposure
`glint-exposure::BroadcastAlertSink` publishes into a bounded `tokio::sync::broadcast::Sender<SpatialAlert>`. Slow or stalled WebSocket clients receive `RecvError::Lagged(skipped)` (counted atomically in `ExposureTelemetry::alerts_lagged_dropped`) and **never** exert backpressure on `WeftEngine` or `CleavePipeline`.

---

## 4. Threading & Physical Signal Parameters

- **Thread Layout**:
  - `M` per-cell `cleave-dsp-cell-{id}` worker threads (optional `core_affinity` pinning).
  - `1` `weft-sdf-infer` fusion/inference/tracking thread (single-writer lock-free `SpatialTrackTable`, optional `core_affinity` pinning).
  - Async `tokio` multi-thread runtime isolated strictly to `glint-exposure` I/O.
- **6G ISAC Physical Parameters (Default 28 GHz FR2 Profile)**:
  - Carrier frequency: $f_c = 28.0\text{ GHz}$ ($\lambda \approx 10.71\text{ mm}$)
  - Bandwidth: $B = 400.0\text{ MHz}$ $\implies \Delta R = c/(2B) = 0.375\text{ m}$
  - Fast-time range bins: $N_r = 64$ (max unambiguous range $\approx 24.0\text{ m}$)
  - Slow-time Doppler bins per CPI: $N_d = 32$ at $T_{\text{sym}} = 100\,\mu\text{s}$ $\implies \Delta v = \lambda/(2 N_d T_{\text{sym}}) \approx 1.674\text{ m/s}$ (unambiguous radial velocity $\pm 26.8\text{ m/s}$)
  - Default urban scene geometry: 4 gNBs on a $20\text{ m} \times 20\text{ m}$ Munich intersection (`(0,0), (20,0), (20,20), (0,20)`).
