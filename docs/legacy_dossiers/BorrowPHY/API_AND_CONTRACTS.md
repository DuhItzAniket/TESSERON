# BorrowPHY — Rust Public API, Tensor Schemas & Contracts

This reference lists the exact public Rust types, tensor layouts, ONNX/TensorRT 11 compilation contracts, and CLI parameters exposed by BorrowPHY for downstream integration in `TESSERON`.

---

## 1. 5G NR OFDM Grid Profiles & Precision Types (`zeph-iq::grid`)

### `SampleDtype` & `F16`
```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SampleDtype {
    F32, // 4 bytes/element
    F16, // 2 bytes/element (half-bandwidth PCIe DMA)
}

#[repr(transparent)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct F16(pub u16); // IEEE 754 binary16
impl F16 {
    pub fn from_f32(value: f32) -> Self;
    pub fn to_f32(self) -> f32;
    pub const fn to_bits(self) -> u16;
}
```

### `OfdmGridShape` & Built-in 5G NR PUSCH Presets
```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct OfdmGridShape {
    pub batch_size: usize,        // Typically 1 for real-time RAN
    pub num_rx_ant: usize,        // N_rx (or 2*N_rx if stacking pilot correlation H_raw)
    pub num_ofdm_symbols: usize,  // 14 (normal CP)
    pub num_subcarriers: usize,   // 12 * N_RB
    pub bits_per_symbol: usize,   // 2=QPSK, 4=16-QAM, 6=64-QAM
}
```

| Preset Constructor | Profile Name | `N_RB` | `N_rx` | Grid (`N_sym × N_sc`) | Mod | Input Tensor (`iq_grid`) | Output Tensor (`llrs`) | Payload/Slot (FP32 / FP16) |
|---|---|---:|---:|---|---|---|---:|---|
| `OfdmGridShape::nr_pusch_compact()` | `compact` | 6 | 2 | `14 × 72` | 16-QAM (`M=4`) | `[1, 4, 14, 72]` (`4,032` elems) | `[1, 14, 72, 4]` (`4,032` bits) | `16.1 KB` / `8.1 KB` |
| `OfdmGridShape::nr_pusch_51rb()` | `51rb` (20 MHz) | 51 | 4 | `14 × 612` | 16-QAM (`M=4`) | `[1, 8, 14, 612]` (`68,544` elems) | `[1, 14, 612, 4]` (`34,272` bits) | `274 KB` / `137 KB` |
| `OfdmGridShape::nr_pusch_273rb()` | `273rb` (100 MHz) | 273 | 4 | `14 × 3276` | 64-QAM (`M=6`) | `[1, 8, 14, 3276]` (`366,912` elems) | `[1, 14, 3276, 6]` (`275,184` bits) | `1.47 MB` / `734 KB` |

> **Pilot-Correlation Note (DeepRx CDL-C)**: For high-mobility 3GPP CDL-C (`30 m/s`), the 4-channel input `[1, 4, 14, 72]` packs `[Re(Y), Im(Y), Re(H_raw), Im(H_raw)]` where `H_raw = Y * conj(P)` at DMRS symbols 2 & 11 (identical shape to `nr_pusch_compact()`, zero Rust runtime changes needed).

---

## 2. Public Rust API Surface

### Crate 1: `zeph-iq` (DMA Pool, Streams, Typestates)
```rust
// Pool construction (allocates pinned host + GPU device memory once)
SlotPool::new(shape: OfdmGridShape, num_slots: usize) -> Result<SlotPool, CudaError>
SlotPool::new_with_dtype(shape: OfdmGridShape, dtype: SampleDtype, num_slots: usize) -> Result<SlotPool, CudaError>
SlotPool::try_acquire(&self) -> Option<PinnedSlot<'_>>
SlotPool::capacity(&self) -> usize
SlotPool::available(&self) -> usize
SlotPool::shape(&self) -> OfdmGridShape
SlotPool::dtype(&self) -> SampleDtype

// CUDA streams & events
CudaStream::new() -> Result<CudaStream, CudaError> // cudaStreamNonBlocking
CudaStream::synchronize(&self) -> Result<(), CudaError>
CudaStream::raw_handle_addr(&self) -> usize

// PinnedSlot<'pool> (= RxSlotBuffer<'pool, HostPinned>)
slot.set_seq(seq: u64)
slot.as_iq_slice() -> &[f32]
slot.as_iq_mut_slice() -> &mut [f32]
slot.as_iq_f16_slice() -> &[F16]
slot.as_iq_f16_mut_slice() -> &mut [F16]
slot.submit_h2d(self, stream: &CudaStream) -> Result<InFlightSlot<'pool>, CudaError>

// InFlightSlot<'pool> (= RxSlotBuffer<'pool, DeviceInFlight>)
slot.device_bindings(&mut self) -> DeviceSlotBindings<'_> // iq_device_addr(), llr_device_addr(), shape(), dtype()
slot.enqueue_d2h(&mut self, stream: &CudaStream) -> Result<(), CudaError>
slot.is_ready(&self) -> bool // non-blocking cudaEventQuery
slot.synchronize(self) -> Result<CompletedSlot<'pool>, CudaError>

// CompletedSlot<'pool> (= RxSlotBuffer<'pool, Completed>)
slot.as_llr_slice() -> &[f32]
slot.as_llr_f16_slice() -> &[F16]
slot.recycle(self) -> PinnedSlot<'pool>
```

### Crate 2: `clasp-rx` (TensorRT Engine & Schema Validation)
```rust
// Schema contract (defaults: iq_tensor_name = "iq_grid", llr_tensor_name = "llrs")
EngineSchema::for_pusch(shape: OfdmGridShape, dtype: TensorDtype) -> EngineSchema

// Engine deserialization + strict load-time validation (name, rank, dims, direction, dtype)
// Dynamic batch (dims[0] == -1) is accepted if spatial dimensions match.
NeuralRxEngine::from_plan_file(path: impl AsRef<Path>, schema: EngineSchema) -> Result<NeuralRxEngine, ClaspError>
NeuralRxEngine::from_plan_bytes(plan_bytes: &[u8], schema: EngineSchema) -> Result<NeuralRxEngine, ClaspError>
NeuralRxEngine::create_context(&self) -> Result<ExecutionContext<'_>, ClaspError>

// Zero-copy inference enqueue (validates slot shape & dtype, binds GPU addrs, calls enqueueV3)
ExecutionContext::enqueue_slot(&mut self, slot: &mut InFlightSlot<'_>, stream: &CudaStream) -> Result<(), ClaspError>

// Mock engine helper for CPU-only CI & unit tests (--features mock-gpu)
build_mock_plan(shape: OfdmGridShape, dtype: TensorDtype) -> Vec<u8>
```

### Crate 3: `borrow-phy-core` (`#![forbid(unsafe_code)]` Orchestrator)
```rust
pub struct PipelineConfig { pub num_streams: usize } // default: 3 (triple-buffered)

pub struct CompletedOutput<'pool> {
    pub slot: CompletedSlot<'pool>,
    pub latency: Duration,
    pub stream_idx: usize,
}

pub enum SubmitOutcome<'pool> {
    Enqueued,
    EnqueuedAndRetired(CompletedOutput<'pool>),
    FrameDropped { seq: u64 },
}

TripleBufferedPipeline::new(
    pool: &'pool SlotPool,
    engine: &'engine NeuralRxEngine,
    config: PipelineConfig,
) -> Result<Self, PipelineError>

// Closed-loop saturation API (retires oldest slot if at full stream depth)
pipe.submit_slot(seq, |iq: &mut [f32]| { ... }) -> Result<SubmitOutcome<'pool>, PipelineError>
pipe.submit_slot_f16(seq, |iq: &mut [F16]| { ... }) -> Result<SubmitOutcome<'pool>, PipelineError>

// Open-loop real-time RAN API (NEVER blocks; drops frame if pool/streams saturated)
// Records latency against `scheduled_at` to eliminate coordinated omission.
pipe.drain_ready(|out: CompletedOutput<'pool>| { ... }) -> Result<usize, PipelineError>
pipe.try_submit_open_loop(seq, scheduled_at, fill_iq, on_complete) -> Result<SubmitOutcome<'pool>, PipelineError>
pipe.try_submit_open_loop_f16(seq, scheduled_at, fill_iq, on_complete) -> Result<SubmitOutcome<'pool>, PipelineError>

// Drain all remaining in-flight slots at shutdown
pipe.flush(|out: CompletedOutput<'pool>| { ... }) -> Result<(), PipelineError>

// Telemetry counters
pipe.frames_submitted() -> u64
pipe.frames_completed() -> u64
pipe.frames_dropped() -> u64
```

### Numerical Parity Module (`borrow-phy-core::parity`)
```rust
read_f32_bin(path: impl AsRef<Path>) -> io::Result<Vec<f32>>
evaluate_llr_parity(actual: &[f32], expected: &[f32], max_abs_tol: f32) -> ParityReport
// ParityReport { count, mae, rmse, max_abs_error, bit_agreement_pct, passed }
```

---

## 3. ONNX / TensorRT 10 & 11 Model Export Contract (`sionna_model/`)

Any neural receiver model executed by BorrowPHY must satisfy:
1. **Named Explicit-Batch Tensors**:
   - Input tensor name: `iq_grid`, shape `[B, 2*N_rx, N_sym, N_sc]` (row-major NCHW), dtype `float32` or `float16`.
   - Output tensor name: `llrs`, shape `[B, N_sym, N_sc, M]` (row-major NHWC), dtype matching input (`float32` or `float16`).
2. **TensorRT 11 Strongly-Typed FP16 Rule** *(critical gotcha!)*:
   - TensorRT 11.5 removed the legacy `--fp16` CLI flag and `EXPLICIT_BATCH` Python flag.
   - Export the ONNX model natively in `float16` (inputs, weights, activations, outputs) and compile with:
     ```bash
     trtexec --onnx=model_fp16.onnx --saveEngine=model_fp16.engine --stronglyTyped
     ```
3. **Architecture Recommendation for $\mu=2$ (`250 µs`) Real-Time**:
   - Use **`BatchNorm2d`** instead of `LayerNormalization` in 2D ResNet blocks — TensorRT folds `BatchNorm2d` directly into `Conv2D` weights, eliminating separate normalization kernels and cutting 6 RB FP16 P50 latency by **2.1×** (`271 µs` → `128.1 µs`).
4. **Binary Test Vector Format (`sionna_model/test_vectors/`)**:
   - `iq_input.bin`: raw little-endian `f32` array matching `iq_grid` length.
   - `llr_expected.bin`: raw little-endian `f32` array matching `llrs` length.
   - `metadata.json`: shape, dtype, SNR, and model info.

---

## 4. `borrow-phy-bench` CLI Reference

```text
borrow-phy-bench [OPTIONS]
  --streams <N>           Concurrent CUDA streams (default: 3)
  --slots <N>             Measured slots (default: 5000)
  --warmup <N>            Warmup slots before timing (default: 500)
  --numerology <0|1|2>    5G NR slot budget: 0=1000us, 1=500us, 2=250us (default: 1)
  --profile <NAME>        compact | 51rb | 273rb (default: compact)
  --dtype <f32|f16>       DMA & TensorRT I/O precision (default: f32)
  --open-loop-us <US>     Enable open-loop paced arrivals every US microseconds
  --engine <PATH>         Serialized TensorRT .engine file (required under --features cuda-trt)
  --parity-dir <DIR>      Directory containing iq_input.bin + llr_expected.bin
  --parity-tol <FLOAT>    Max absolute error tolerance for parity check (default: 1e-2)
  --csv <PATH>            Append machine-readable result row to CSV file
```
