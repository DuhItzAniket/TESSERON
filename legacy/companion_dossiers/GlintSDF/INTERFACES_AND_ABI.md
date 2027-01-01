# GlintSDF — Wire Formats, `#[repr(C)]` ABI, Rust Traits & API Contracts

This document specifies every binary contract, Rust trait, and network API exposed by **GlintSDF** so downstream or upstream 6G subsystems in `TESSERON` can bind directly with zero-copy safety.

---

## 1. Compile-Time Constants (`glint-proto`)

| Constant | Value | Meaning |
| :--- | :--- | :--- |
| `NUM_RANGE_BINS` | `64` | Fast-time delay/range taps per CIR |
| `NUM_DOPPLER_BINS` | `32` | Slow-time OFDM symbols per Coherent Processing Interval (CPI) |
| `MAX_COMM_PAYLOAD` | `256` | Inline fixed byte capacity for communication payloads in `RadioFrame` |
| `TRACE_MAGIC` | `b"GLINTSDF"` | 8-byte binary trace header magic |
| `TRACE_VERSION` | `1` | Binary trace schema version |
| `MAX_CELLS` (`weft-sdf`) | `64` | Maximum concurrent gNB cells in `MultiCellCorrelator` |
| `MAX_TRACKS` (`weft-sdf`) | `64` | Fixed-capacity lock-free `SpatialTrackTable` slots |

---

## 2. Zero-Copy `#[repr(C)]` Structs (`crates/glint-proto/src/frames.rs`)

All wire structs are `#[repr(C)]`, `Copy`, and contain zero heap pointers.

### Discriminants
- `FrameKind` (`#[repr(u8)]`): `Communication = 0`, `SensingEcho = 1`
- `TargetClass` (`#[repr(u8)]`): `Clutter = 0`, `Pedestrian = 1`, `Vehicle = 2`, `Uav = 3`, `Unknown = 255`

### `Complex32` (8 bytes, align 4)
```rust
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Complex32 {
    pub re: f32,
    pub im: f32,
}
```

### `StageTimestamps` (32 bytes, align 8)
```rust
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StageTimestamps {
    pub t_rf_ingress_ns: u64,
    pub t_cleave_done_ns: u64,
    pub t_weft_infer_done_ns: u64,
    pub t_alert_emit_ns: u64,
}
```
Helper methods: `cleave_latency_ns()`, `weft_latency_ns()`, `emit_latency_ns()`, `e2e_latency_ns()`.

### `RadioFrame` (Ingress Mixed ISAC Frame)
```rust
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RadioFrame {
    pub kind: u8,                                // 0 = Comm, 1 = SensingEcho
    pub _pad: u8,
    pub cell_id: u16,
    pub frame_seq: u32,
    pub t_rf_ingress_ns: u64,
    pub payload_len: u16,
    pub symbol_idx: u16,
    pub carrier_freq_ghz: f32,
    pub bandwidth_mhz: f32,
    pub _reserved: u32,
    pub comm_payload: [u8; 256],                 // Used when kind == 0
    pub cir_taps: [Complex32; 64],               // Used when kind == 1
}
```

### `DelayDopplerMap` (CleaveSDF → WeftSDF Handoff)
```rust
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DelayDopplerMap {
    pub cell_id: u16,
    pub num_range_bins: u16,                     // 64
    pub num_doppler_bins: u16,                   // 32
    pub _pad: u16,
    pub frame_seq: u32,
    pub range_resolution_m: f32,                 // 0.375 m @ 400 MHz
    pub velocity_resolution_mps: f32,            // 1.674 m/s @ 28 GHz, 32x100us
    pub timestamps: StageTimestamps,
    pub power_db: [[f32; 64]; 32],               // [doppler_bin][range_bin], FFT-shifted
}
```

### `SpatialAlert` (WeftSDF Output — Zero-Copy UDP & JSON WebSocket)
```rust
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SpatialAlert {
    pub alert_id: u64,
    pub track_id: u32,
    pub contributing_cells_mask: u32,            // Bitmask of contributing gNB cell_ids
    pub target_class: u8,                        // TargetClass discriminant
    pub _pad: [u8; 3],
    pub confidence: f32,
    pub range_m: f32,                            // Distance from scene origin (m)
    pub pos_x_m: f32,                            // 2D trilaterated X (m)
    pub pos_y_m: f32,                            // 2D trilaterated Y (m)
    pub vel_x_mps: f32,                          // 2D reconstructed Vx (m/s)
    pub vel_y_mps: f32,                          // 2D reconstructed Vy (m/s)
    pub speed_mps: f32,                          // sqrt(vx^2 + vy^2)
    pub timestamps: StageTimestamps,
}
```
Raw zero-copy byte serialization: `SpatialAlert::as_bytes(&self) -> &[u8]` and `SpatialAlert::from_bytes(&[u8]) -> Option<Self>`.

---

## 3. Binary CIR Trace File Format (`GLINTSDF`, Little-Endian)

Used interchangeably by Python (`sionna_rt_gen`), Rust (`glint-bench`), and Go (`go_sdf_baseline`):

1. **`TraceFileHeader` (40 bytes, Python struct `<8s5I3f`)**:
   - `magic: [u8; 8]` (`b"GLINTSDF"`)
   - `version: u32` (`1`)
   - `num_cells: u32`, `num_cpis: u32`, `num_range_bins: u32` (`64`), `num_doppler_bins: u32` (`32`)
   - `carrier_freq_ghz: f32` (`28.0`), `bandwidth_mhz: f32` (`400.0`), `symbol_duration_us: f32` (`100.0`)
2. **Repeated `num_cpis` times**:
   - **`GroundTruthLabel` (32 bytes, Python struct `<IB3x6f`)**:
     `cpi_idx: u32`, `target_class: u8`, `_pad: [u8; 3]`, `pos_x_m`, `pos_y_m`, `vel_x_mps`, `vel_y_mps`, `range_from_origin_m`, `radial_velocity_mps`
   - **For each `cell` in `0..num_cells`**, **for each `sym` in `0..num_doppler_bins`**:
     - `64` interleaved `Complex32` taps (`<128f` = 512 bytes: `re0, im0, re1, im1, ...`)

---

## 4. Extensible Rust Traits

### `weft_sdf::SensingInferenceEngine`
```rust
pub trait SensingInferenceEngine: Send {
    fn infer(&mut self, map: &DelayDopplerMap) -> Option<RawDetection>;
    fn backend_name(&self) -> &'static str;
}
```
Built-in implementations:
- `OrtInferenceEngine` — Dynamic ONNX Runtime (`ort` 2.0.0-rc.15, reads `ORT_DYLIB_PATH`, input tensor `range_doppler` `[1, 1, 32, 64] f32` normalized `(dB + 120)/120`, output tensor `logits` `[1, 4] f32`).
- `CfarHeuristicEngine` — Zero-dependency 2D CA-CFAR + Doppler signature classifier.

### `weft_sdf::AlertSink`
```rust
pub trait AlertSink: Send {
    fn emit(&mut self, alert: SpatialAlert);
}
```
Built-in implementations:
- `ChannelAlertSink` (`crossbeam_channel::Sender<SpatialAlert>`)
- `UdpAlertSink` (non-blocking UDP datagrams carrying `alert.as_bytes()`)
- `glint_exposure::BroadcastAlertSink` (non-blocking `tokio::sync::broadcast::Sender<SpatialAlert>`)

---

## 5. Network APIs (`glint-exposure` & gRPC)

### HTTP / WebSocket (`glint-sdf-server`)
- `GET /health` → `{"service": "glint-sdf-exposure", "status": "ok"}`
- `GET /v1/telemetry` → `{"service": "glint-sdf-exposure", "status": "ok", "alerts_published": u64, "alerts_lagged_dropped": u64, "active_ws_subscribers": usize}`
- `WS /v1/ws/alerts?max_range_m=15.0&min_confidence=0.7` → Streams JSON-serialized `SpatialAlert` frames with server-side range/confidence filtering.

### gRPC Service Schema ([proto/glint_sdf.proto](proto/glint_sdf.proto))
- `service SensingDataFunction` (`package glint.sdf.v1`):
  - `rpc SubscribeSpatialAlerts(AlertSubscription) returns (stream SpatialAlertMsg);`
  - `rpc GetTelemetry(TelemetryRequest) returns (TelemetryResponse);`
