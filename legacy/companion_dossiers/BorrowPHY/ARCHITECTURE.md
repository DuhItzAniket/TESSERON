# BorrowPHY — Architecture & Formal Safety Model

---

## 1. Crate Dependency Graph & Trust Boundaries

BorrowPHY separates all hardware FFI from orchestration into four crates with strict `unsafe` isolation boundaries:

```mermaid
flowchart LR
    subgraph Offline["Offline Training & Compilation (sionna_model/)"]
        Sionna["NVIDIA Sionna 2.x\n5G NR PUSCH DeepRx / ResNet-2D\n[B, C_in, 14, 12*N_RB]"]
        ONNX["ONNX Export\nFP32 or Strongly-Typed FP16\n(BatchNorm2d folded)"]
        TRT["trtexec --stronglyTyped\nTensorRT 10/11 .engine"]
        Sionna --> ONNX --> TRT
    end

    subgraph ZephIQ["crates/zeph-iq (deny unsafe outside ffi.rs: 92 LOC)"]
        Pool["SlotPool\nPre-alloc cudaHostAlloc + cudaMalloc\nLock-free SpscIndexRing"]
        Pinned["PinnedSlot<'pool>\n(HostPinned)\nas_iq_mut_slice() / as_iq_f16_mut_slice()"]
        InFlight["InFlightSlot<'pool>\n(DeviceInFlight)\nHost access FORBIDDEN"]
        Completed["CompletedSlot<'pool>\n(Completed)\nas_llr_slice() / as_llr_f16_slice()"]
        Pool -- "try_acquire()" --> Pinned
        Pinned -- "submit_h2d(self, &stream)\n[moves self]" --> InFlight
        InFlight -- "synchronize(self)\n[CudaEvent]" --> Completed
        Completed -- "recycle() / drop()\n[0 allocs, lock-free]" --> Pool
    end

    subgraph ClaspRX["crates/clasp-rx (deny unsafe outside ffi.rs: 30 LOC)"]
        Engine["NeuralRxEngine\nLoad-time schema verification\n(name, rank, dims, dir, dtype)"]
        Ctx["ExecutionContext<'engine>\nPer-stream RAII context\nenqueueV3(stream)"]
        Engine -. "&'engine" .-> Ctx
    end

    subgraph Core["crates/borrow-phy-core (#![forbid(unsafe_code)]: 0 LOC)"]
        Pipe["TripleBufferedPipeline<'pool, 'engine>\nClosed-loop + Open-loop RAN pacing\nNon-blocking cudaEventQuery harvest"]
    end

    TRT --> Engine
    InFlight -. "DeviceSlotBindings<'slot>\n(zero-copy GPU addrs)" .-> Ctx
    Completed -- "Zero-copy &[f32] / &[F16] LLRs" --> Pipe
```

---

## 2. Typestate Automaton for Asynchronous GPU Buffers (`zeph-iq`)

Every pre-allocated slot is represented by a zero-cost phantom-typed handle:

```rust
pub struct RxSlotBuffer<'pool, S: SlotState> { ... }
```

The `SlotState` trait is sealed to exactly three uninhabited marker types:
- `HostPinned` (`PinnedSlot<'pool>`): Host owns the page-locked I/Q memory and may populate samples via `as_iq_mut_slice()` (FP32) or `as_iq_f16_mut_slice()` (FP16).
- `DeviceInFlight` (`InFlightSlot<'pool>`): Slot has been submitted via `cudaMemcpyAsync(H2D)` onto a non-blocking CUDA stream. **No host slice accessors exist on this type.** Exposes `device_bindings()` (`DeviceSlotBindings<'slot>`) for zero-copy TensorRT binding, `enqueue_d2h(&stream)`, `is_ready()` (`cudaEventQuery`), and `synchronize(self)`.
- `Completed` (`CompletedSlot<'pool>`): The slot's `CudaEvent` has completed. Host may read demapped LLRs zero-copy via `as_llr_slice()` / `as_llr_f16_slice()`, then either call `.recycle()` (direct transition back to `PinnedSlot` without touching the ring) or drop it (returns the slot index to `SpscIndexRing`).

### Affine State Transitions
1. `SlotPool::try_acquire(&'pool self) -> Option<PinnedSlot<'pool>>` — non-blocking, zero-allocation pop from `SpscIndexRing`. Returns `None` under overload so the caller can count real-time frame drops immediately.
2. `PinnedSlot::submit_h2d(self, stream: &CudaStream) -> Result<InFlightSlot<'pool>, CudaError>` — **consumes `self` by value**, enqueues `cudaMemcpyAsync(H2D)`, records a CUDA event, and returns `InFlightSlot`.
3. `ExecutionContext::enqueue_slot(&mut self, slot: &mut InFlightSlot<'_>, stream: &CudaStream)` — verifies grid shape & element dtype, binds `iq_device_addr()` and `llr_device_addr()` directly via `setTensorAddress`, and calls `enqueueV3(stream)`.
4. `InFlightSlot::enqueue_d2h(&mut self, stream: &CudaStream)` — enqueues `cudaMemcpyAsync(D2H)` of output LLRs and records the completion `CudaEvent`.
5. `InFlightSlot::synchronize(self) -> Result<CompletedSlot<'pool>, CudaError>` — **consumes `self` by value**, calls `cudaEventSynchronize`, and yields `CompletedSlot`.

### Defensive Unwind Safety (`Drop`)
If an `InFlightSlot` is dropped unexpectedly (e.g., error early-return or panic unwind), `Drop for RxSlotBuffer<'_, S>` checks `S::NEEDS_SYNC_ON_DROP` (`true` for `DeviceInFlight`) and automatically invokes `cudaEventSynchronize` **before** releasing the exclusive lease and pushing `slot_id` back into `SpscIndexRing`. A live GPU DMA transfer can therefore never overlap a recycled slot.

---

## 3. Formal Compile-Time Safety Guarantees (CI-Verified via `compile_fail` Doctests)

Because `RxSlotBuffer` does not implement `Copy` or `Clone` and binds lifetimes `'pool` and `'engine`, the Rust compiler statically rejects **5/5 classes of baseband GPU hazards** with zero runtime cost:

| # | Baseband Memory / Stream Hazard | Rust Compiler Mechanism | Compile Error | Verified Doctest |
|---|---|---|---|---|
| 1 | **Concurrent host I/Q write during H2D DMA** | `submit_h2d(self)` moves `PinnedSlot` by value | `E0382` (use of moved value) | `crates/zeph-iq/src/lib.rs:16` |
| 2 | **`SlotPool` use-after-free while slot is in flight** | `InFlightSlot<'pool>` holds `&'pool SlotPool` | `E0505` (moved while borrowed) | `crates/zeph-iq/src/lib.rs:34` |
| 3 | **Premature host LLR read before `cudaEventSynchronize`** | `as_llr_slice()` only exists on `CompletedSlot` | `E0599` (no method found) | `crates/zeph-iq/src/lib.rs:51` |
| 4 | **Double-submission of one slot to two CUDA streams** | Affine ownership (`!Copy`, `!Clone`) on `PinnedSlot` | `E0382` (use of moved value) | `crates/zeph-iq/src/lib.rs:67` |
| 5 | **`NeuralRxEngine` (`ICudaEngine`) dropped before `ExecutionContext`** | `ExecutionContext<'engine>` holds `&'engine NeuralRxEngine` | `E0505` (moved while borrowed) | `crates/clasp-rx/src/lib.rs:16` |

---

## 4. Lock-Free Ring Buffer & Zero Steady-State Allocations

- **`SlotPool`**: Allocates all `cudaHostAlloc` (page-locked host) and `cudaMalloc` (device) buffers once at startup. Every slot holds an `AtomicBool` exclusive-lease guard (`ExclusiveSlotLease`) as defense-in-depth inside `ffi.rs`.
- **`SpscIndexRing`**: A 100% safe, zero-dependency lock-free single-producer/single-consumer ring buffer of slot indices (`usize`), with `#[repr(align(64))]` cache-line padding separating `head` and `tail` `AtomicUsize` cursors using `Acquire`/`Release` ordering to eliminate false sharing.
- **Steady-State Behavior**: Zero heap allocations, zero `Mutex` locks, and zero intermediate CPU/GPU staging buffers on the hot path.

---

## 5. TensorRT 10/11 C-ABI Shim (`clasp-rx`)

TensorRT's native API is C++17 (`nvinfer1::IRuntime`, `ICudaEngine`, `IExecutionContext`). Rather than pulling heavy bindgen/cxx toolchains, `clasp-rx` compiles a self-contained **140-line C++17 shim** (`crates/clasp-rx/cpp/trt_shim.h` and `trt_shim.cpp`) via `build.rs` exposing exactly **6 opaque C-ABI functions**:
1. `bphy_trt_engine_deserialize(plan_bytes, len, &out_engine)`
2. `bphy_trt_engine_destroy(engine)`
3. `bphy_trt_engine_get_tensor_info(engine, name, &out_desc)` (queries rank, dims, dtype, input/output direction via TensorRT 10/11 `getTensorShape` / `getTensorDataType` / `getTensorIOMode`)
4. `bphy_trt_context_create(engine, &out_ctx)`
5. `bphy_trt_context_destroy(ctx)`
6. `bphy_trt_context_enqueue_v3(ctx, iq_name, iq_dev_ptr, llr_name, llr_dev_ptr, cuda_stream)` (`setTensorAddress` + `enqueueV3`)

---

## 6. Audited `unsafe` Trusted Computing Base (TCB)

Enforced automatically on every commit by `scripts/audit_unsafe.py` and workspace lint `clippy::undocumented_unsafe_blocks = "deny"`:

| Crate | Total Code LOC | `unsafe` LOC | `unsafe` Blocks | `unsafe` % | Policy |
|---|---:|---:|---:|---:|---|
| `zeph-iq` | 1,098 | 92 | 44 | 8.38% | `#![deny(unsafe_code)]` outside `ffi.rs` |
| `clasp-rx` | 774 | 30 | 13 | 3.88% | `#![deny(unsafe_code)]` outside `ffi.rs` |
| `borrow-phy-core` | 504 | **0** | **0** | **0.00%** | `#![forbid(unsafe_code)]` |
| `borrow-phy-bench` | 530 | 6 | 2 | 1.13% | Optional `nvtx` profiler markers only |
| **Total Workspace** | **2,906** | **128** | **59** | **4.40%** | **Budget < 300 LOC (PASS)** |
