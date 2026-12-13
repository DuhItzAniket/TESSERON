# Ferricage — Crate & CLI API Reference

## 1. Workspace Dependencies & Build Profiles

- **Rust Edition:** `2021` (verified on Rust `1.100.0` / stable)
- **Core Dependencies (`Cargo.toml`):**
  - `wasmtime = "27"` (`default-features = false`, features: `["cranelift", "runtime", "pooling-allocator", "parallel-compilation"]`)
  - `rtrb = "0.3"` (lock-free SPSC ring buffers)
  - `hdrhistogram = "7.5"` (high-dynamic-range nanosecond tail-latency histograms)
  - `libc = "0.2"` (Linux `sched_setaffinity` core pinning)
  - `clap = "4.5"` (`derive`), `anyhow = "1.0"`, `thiserror = "2.0"`
- **Release Profile:** `opt-level = 3`, `lto = "thin"`, `codegen-units = 1`, `panic = "abort"`
- **Wasm Guest Flags (`.cargo/config.toml`):**
  ```toml
  [target.wasm32-unknown-unknown]
  rustflags = [
      "-C", "target-feature=+simd128,+bulk-memory",
      "-C", "link-arg=-zstack-size=32768",
      "-C", "link-arg=--initial-memory=131072",
      "-C", "link-arg=--max-memory=262144",
  ]
  ```

---

## 2. Crate `ferricage-dapp-sdk`

`#![cfg_attr(target_arch = "wasm32", no_std)]` — Dual `rlib` + `cdylib` crate.

| Symbol | Location | Description |
| :--- | :--- | :--- |
| `SlotTelemetry` | `src/lib.rs` | 64 B `#[repr(C)]` telemetry input; `.as_bytes() -> &[u8; 64]`, `::from_bytes(&[u8; 64])` |
| `LinkAdaptationAction` | `src/lib.rs` | 32 B `#[repr(C)]` actuation output; `::from_bytes(&[u8; 32])`, `::safe_fallback(&SlotTelemetry)` |
| `TraceHeader` | `src/lib.rs` | 32 B `#[repr(C)]` binary trace header (`TRACE_MAGIC = *b"FERRICAG"`, `TRACE_VERSION = 1`) |
| `FaultMode` | `src/lib.rs` | `None=0`, `InfiniteLoop=1`, `OutOfBoundsPanic=2`, `MemoryExhaustion=3` |
| `mlp::infer_link_adaptation(&SlotTelemetry) -> LinkAdaptationAction` | `src/mlp.rs` | Zero-alloc Q7 INT8 `8->16->16->29` MLP forward pass |
| `beam_tracker::infer_beam_tracking(&SlotTelemetry) -> LinkAdaptationAction` | `src/beam_tracker.rs` | Zero-alloc Q7 INT8 `6->8->5` mmWave 64-beam delta classifier |
| `weights::{W1, B1, W2, B2, W3, B3, MCS_SPECTRAL_EFFICIENCY}` | `src/weights.rs` | Auto-generated Q7 INT8 weights trained on NVIDIA L4 GPU Sionna `CDL-C` + 3GPP TS 38.214 SE table |

---

## 3. Crate `marrow-wasm`

Deterministic Wasmtime AOT execution engine and zero-allocation instance object pool.

### `MarrowConfig` (`src/config.rs`)
```rust
pub struct MarrowConfig {
    pub pool_size: usize,                // Default: 16
    pub enable_fuel_metering: bool,      // Default: true
    pub fuel_budget: u64,                // Default: 50_000 (~7,400 used by INT8 MLP)
    pub max_memory_bytes: usize,         // Default: 256 * 1024 (256 KiB)
    pub use_pooling_allocator: bool,     // Default: true
    pub enable_epoch_interruption: bool, // Default: false (prefer fuel; see ablation)
    pub epoch_deadline_ticks: u64,       // Default: 4
}
```

### `MarrowEngine` (`src/engine.rs`)
- `MarrowEngine::new(config: MarrowConfig) -> Result<Self, MarrowError>`
- `precompile_to_cwasm(&self, wasm_path, cwasm_path) -> Result<usize, MarrowError>`
- `unsafe fn load_cwasm(&self, cwasm_path) -> Result<Module, MarrowError>`
- `load_wasm_file(&self, wasm_path) -> Result<Module, MarrowError>`
- `load_wasm_bytes(&self, wasm_bytes: &[u8]) -> Result<Module, MarrowError>`

### `InstancePool` (`src/pool.rs`)
- `InstancePool::new(engine: MarrowEngine, module: Module) -> Result<Self, MarrowError>`
- `warmup(&mut self, iterations_per_slot: usize)` — touches all pages and warms CPU I-cache before measurement
- `invoke_slot(&mut self, slot_idx: usize, telemetry: &SlotTelemetry) -> Result<InvocationOutcome, TrapEvent>` — **zero-alloc hot path**
- `invoke_beam_slot(&mut self, slot_idx: usize, telemetry: &SlotTelemetry) -> Result<InvocationOutcome, TrapEvent>` — heterogeneous mmWave beam tracker invocation
- `invoke_slot_marshaled(&mut self, slot_idx: usize, telemetry: &SlotTelemetry) -> Result<u32, TrapEvent>` — scalar-marshaled ABI ablation entrypoint
- `recover_instance(&mut self, slot_idx: usize) -> Result<u64, MarrowError>` — isolated slot re-instantiation returning recovery duration in nanoseconds
- `total_linear_memory_bytes(&self) -> usize`

### `EpochTicker` (`src/epoch.rs`) & `wasi_nn_hook` (`src/wasi_nn_hook.rs`)
- `EpochTicker::start(engine: Engine, tick_interval_us: u64) -> Self` (RAII background ticker thread)
- `register_wasi_nn_hostcall(linker: &mut Linker<HostState>) -> Result<(), MarrowError>`

---

## 4. Crate `quell-du`

Real-time DU scheduler, fault-containment watchdog, binary trace loader, and CLI binary.

### Library API (`src/scheduler.rs`, `src/telemetry.rs`)
- `load_binary_trace(path) -> Result<(TraceHeader, Vec<SlotTelemetry>)>`
- `generate_synthetic_telemetry(num_slots, num_ues, tti_us) -> Vec<SlotTelemetry>`
- `pin_current_thread_to_core(core_id: usize)`
- `run_quell_pipeline(pool: InstancePool, telemetry_stream: Vec<SlotTelemetry>, cfg: &QuellConfig) -> Result<QuellReport>`
- `QuellReport::{print_summary(&self, label), csv_header(), to_csv_row(&self, scenario, ues, cold_start_us)}`

### CLI Binary (`quell-du`)
```bash
./target/release/quell-du \
  --wasm target/wasm32-unknown-unknown/release/ferricage_dapp_sdk.wasm \
  --aot-cache /tmp/link_adapt.cwasm \
  --trace sionna_env/traces/cdl_c_trace.bin \
  --tti-us 500 \
  --deadline-us 200 \
  --fuel-budget 50000 \
  --pin-core 0 \
  --inject-faults --fault-interval 50 \
  --export-timeline benchmarks/fault_isolation_timeline.csv
```
Optional flags: `--slots <N>`, `--ues <U>`, `--epoch-watchdog`.

---

## 5. Crate `ferricage-bench`

Multi-baseline, multi-UE scaling, 100k-TTI endurance, Fuel-vs-Epoch ablation, and CSV export suite:

```bash
./target/release/ferricage-bench \
  --slots 10000 \
  --endurance-slots 100000 \
  --ue-counts 1,10,50,100 \
  --fuel-budget 50000 \
  --pin-core 0 \
  --export-csv benchmarks/ferricage_eval_results.csv
```
