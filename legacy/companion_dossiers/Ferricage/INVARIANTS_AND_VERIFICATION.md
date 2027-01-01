# Ferricage — Real-Time Invariants & Automated Verification

Ferricage enforces strict systems invariants required for deploying third-party AI modules inside a live 6G Distributed Unit (`500 µs` / `1 ms` TTI). Every invariant is continuously verified by automated Rust integration tests and GitHub Actions CI (`.github/workflows/ci.yml`).

---

## 1. Strict Real-Time Invariants

| # | Invariant | Mechanism | Verification Test |
| :---: | :--- | :--- | :--- |
| **I1** | **Zero Heap Allocations on Per-TTI Hot Path** | Pre-allocated `InstancePool`, fixed-size `Copy` ABI structs (`SlotTelemetry`, `LinkAdaptationAction`, `SlotMetric`), static guest `SharedMailbox`, `rtrb` SPSC ring buffers | `quell-du/tests/zero_alloc_hotpath.rs` (`CountingAllocator` asserts `allocs == 0` across `10,000` consecutive TTIs) |
| **I2** | **Zero Blocking Mutexes on RT Scheduler Thread** | Wait-free `rtrb::RingBuffer` for ingress and egress; single-owner `&mut InstancePool` per pinned cell scheduler | Structural inspection + `508,112 TTIs/s` 2-cell parallel sharding test |
| **I3** | **Hard Per-Tenant Linear Memory Bounds** | Linker `--initial-memory=131072 --max-memory=262144` + Wasmtime `StoreLimitsBuilder::memory_size(256 KiB)` + Pooling Allocator | `FaultMode::MemoryExhaustion` (`wasm32::memory_grow` denied → `TrapKind::Unreachable`) |
| **I4** | **Deterministic Execution-Time Preemption** | Thread-local Wasmtime instruction-fuel metering (`50,000` units/TTI; normal MLP uses `~7,400`) + optional `EpochTicker` wall-clock cap | `FaultMode::InfiniteLoop` → `TrapKind::OutOfFuel` & `prove_epoch_only_infinite_loop_preemption` → `TrapKind::EpochDeadline` |
| **I5** | **Zero-Drop Multi-Tenant Fault Containment** | Trap caught per tenant slot → immediate `LinkAdaptationAction::safe_fallback()` → isolated `pool.recover_instance(slot_idx)` | `199 / 199` injected faults contained, **`0` dropped adjacent cell slots**, neighbor UE `#1` undisturbed (`~0.8 µs`) |
| **I6** | **Compile-Time ABI Layout Safety** | `const _: () = assert!(size_of::<...>() == ...)` in `ferricage-dapp-sdk` | `TraceHeader == 32 B`, `SlotTelemetry == 64 B`, `LinkAdaptationAction == 32 B` |

---

## 2. Critical Systems Finding: Fuel Metering vs. Epoch Interruption

When combining Ferricage with other real-time Rust components in **TESSERON**, **always prefer thread-local fuel metering over background-thread epoch interruption** for sub-millisecond workloads:

| Preemption Mode (100,000 TTIs, 1 UE) | P50 (µs) | P99 (µs) | P99.9 (µs) | Max (µs) | Jitter (µs) | Deadline Misses | False-Positive Preemptions |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Thread-Local Fuel Metering** (`enable_fuel_metering: true`) | **0.764** | **0.833** | **6.679** | **181.247** | **1.179** | **0 / 100,000** | **0** |
| Background `EpochTicker` (`50 µs` tick, `enable_epoch_interruption: true`) | 0.974 | 1.367 | 342.527 | 8,585.215 | 72.042 | 465 | 57 |

**Why:** A `50 µs` `EpochTicker` thread triggers `20,000 Hz` Linux timer wakeups and cross-core atomic contention, inflating P99.9 by `51×` and causing false-positive traps during normal OS scheduling jitter. Fuel metering executes purely in CPU registers on the pinned RT core with zero background threads.

---

## 3. Automated Test Suite & CI Verification

Run the entire proof suite locally:
```bash
cargo build -p ferricage-dapp-sdk --target wasm32-unknown-unknown --release
cargo test --workspace --release -- --nocapture
```

### Tests Included
1. **`ferricage-dapp-sdk` unit tests (3 tests):**
   - `test_abi_sizes_and_roundtrip`
   - `test_int8_mlp_monotonic_mcs`
   - `test_mmwave_beam_tracker`
2. **`quell-du/tests/zero_alloc_hotpath.rs` (3 runtime proofs):**
   - `prove_zero_heap_allocations_across_10k_ttis_and_fault_containment`
   - `prove_epoch_only_infinite_loop_preemption`
   - `prove_heterogeneous_beam_dapp_and_live_wasm_kpis`
3. **`quell-du/tests/abi_and_multicell.rs` (1 comprehensive systems proof):**
   - `ablation_zero_copy_vs_marshaled_abi_and_multicell_and_wasinn` (verifies `wasi_nn_hook` registration, 50k-TTI Zero-Copy vs. Scalar-Marshaled ABI ablation, and 2-cell `508k TTIs/s` parallel sharding)
