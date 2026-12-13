# Ferricage — System Architecture

## 1. End-to-End Architectural Planes

Ferricage strictly separates **offline wireless AI physics/training** from **deterministic sub-millisecond online execution** inside the 6G Distributed Unit (DU):

```mermaid
flowchart TB
    subgraph Offline["1. Offline Physics & Training Plane (Python + NVIDIA Sionna 1.x on GPU)"]
        SIO["sionna_env/generate_traces.py\n3GPP TR 38.901 CDL-A / CDL-C / TDL-A\nExports packed .bin traces (32B hdr + 64B/rec)"]
        QAT["sionna_env/train_qat_mlp.py\nMomentum SGD + Asymmetric BLER-Safe Targets\nExports Q7 INT8 weights.rs (1.1 KiB)"]
        SIO --> QAT
    end

    subgraph Guest["2. dApp Compilation Plane (#![no_std] Rust -> wasm32-unknown-unknown)"]
        SDK["crates/ferricage-dapp-sdk\nStatic 64B-aligned SharedMailbox\n+simd128, +bulk-memory, 32 KiB stack\n128 KiB initial / 256 KiB max linear memory"]
        MLP["mlp.rs: 8->16->16->29 Q7 INT8 MLP\n(848 MACs, ~7,341–7,405 fuel/TTI)"]
        BEAM["beam_tracker.rs: 6->8->5 mmWave 64-Beam Tracker\n(88 MACs, <5,000 fuel/TTI)"]
        QAT --> MLP
        SDK --- MLP
        SDK --- BEAM
    end

    subgraph Host["3. Online 6G DU Real-Time Runtime (Rust Host — Zero Heap Allocs, Zero Mutexes)"]
        ING["Producer / L1 Telemetry Ingress\nWait-Free rtrb::RingBuffer<SlotTelemetry>"]
        QD["crates/quell-du (RT Scheduler Thread)\nOptional Core Pinning (sched_setaffinity)\nDeadline Watchdog + Safe-Mode Fallback"]
        MW["crates/marrow-wasm (MarrowEngine + InstancePool)\nCranelift AOT (.cwasm, 39 KiB)\nWasmtime Pooling Allocator + StoreLimits\nThread-Local Fuel Metering (+ optional EpochTicker)\nBounded wasi_nn_hook Hostcall"]
        EGR["Metrics Egress\nWait-Free rtrb::RingBuffer<SlotMetric>\nhdrhistogram + off-hot-path timeline CSV"]
        ING --> QD
        QD <-->|Zero-Copy 64B write / 32B read| MW
        QD --> EGR
    end

    Guest -->|AOT precompile_to_cwasm| MW
```

---

## 2. Cargo Workspace & Crate Dependency Graph

```text
Ferricage/
├── .cargo/config.toml              # wasm32-unknown-unknown SIMD128 + bounded memory flags
├── Cargo.toml                      # Workspace root (resolver = "2", release LTO=thin, panic=abort)
└── crates/
    ├── ferricage-dapp-sdk/         # rlib (host ABI) + cdylib (wasm32 guest binary)
    ├── marrow-wasm/                # depends on: ferricage-dapp-sdk, wasmtime 27, thiserror
    ├── quell-du/                   # depends on: ferricage-dapp-sdk, marrow-wasm, rtrb, hdrhistogram, libc, clap
    └── ferricage-bench/            # depends on: ferricage-dapp-sdk, marrow-wasm, quell-du, hdrhistogram, clap
```

Key design property: **`ferricage-dapp-sdk` is dual-compiled**:
1. As a native Rust `rlib` on `x86_64` / `aarch64` so `marrow-wasm`, `quell-du`, and `ferricage-bench` import the exact same `#[repr(C)]` ABI types and native reference `mlp::infer_link_adaptation` function (guaranteeing zero ABI drift).
2. As a `#![no_std]` WebAssembly `cdylib` (`target/wasm32-unknown-unknown/release/ferricage_dapp_sdk.wasm`, `~581 KiB` unstripped `.wasm` → **`39 KiB` native Cranelift AOT `.cwasm`**).

---

## 3. Threading & Memory Topology

### Threading Model (`quell-du/src/scheduler.rs`)
`run_quell_pipeline` splits execution into 3 decoupled OS threads communicating exclusively via lock-free Single-Producer Single-Consumer (`rtrb::RingBuffer`) queues (default capacity `4,096` slots):
1. **Telemetry Producer Thread:** Feeds `SlotTelemetry` (64 B `Copy` structs) from a pre-loaded Sionna binary trace or synthetic generator into `ingress_tx`. Optionally stamps `fault_mode` onto a designated `rogue_ue_id` for fault-containment evaluation.
2. **Real-Time DU Scheduler Thread (Hot Path):**
   - Optionally pinned to a dedicated Linux CPU core via `libc::sched_setaffinity`.
   - Warms all pre-allocated Wasm linear-memory pages and CPU I-cache before entering the timed loop (`pool.warmup(32)`).
   - Pops `SlotTelemetry` from `ingress_rx`, maps `pool_idx = (ue_id as usize) % pool_size`, invokes `pool.invoke_slot(pool_idx, &telemetry)`, pushes a stack-allocated `SlotMetric` (`Copy`) into `egress_tx`.
   - **Zero heap allocations** and **zero blocking mutexes** occur anywhere in this loop.
3. **Observability / Collector Thread:** Drains `egress_rx`, records nanosecond latencies into `hdrhistogram::Histogram` (3 significant digits), tracks fault counters, and optionally writes per-slot noisy-neighbor CSV timelines off the hot path.

### Memory Isolation & Pooling (`marrow-wasm/src/engine.rs` & `pool.rs`)
- **Wasmtime Pooling Allocator:** Configured with `total_core_instances = pool_size + 4`, `total_memories = pool_size + 4`, `max_memories_per_module = 1`, `max_memory_size = 256 KiB`.
- **Guest Linker Bounds (`.cargo/config.toml`):** `-zstack-size=32768`, `--initial-memory=131072` (2 Wasm pages = `128 KiB`), `--max-memory=262144` (4 Wasm pages = `256 KiB`).
- **Per-Tenant `StoreLimits`:** Enforces `memory_size(256 KiB)`, `instances(1)`, `tables(1)` on every `Store<HostState>`. Any rogue `memory.grow` beyond `256 KiB` is immediately denied by Wasmtime.
- **Zero-Copy Linear Memory Mailbox:** At `PooledInstance::instantiate()` startup, the host queries `ferricage_telemetry_ptr()` and `ferricage_action_ptr()` once and validates bounds. Per-TTI calls perform a single `64 B` `copy_from_slice` into linear memory and a `32 B` `copy_from_slice` out—no allocator calls, no serialization, no string parsing.

---

## 4. Fault Isolation & Recovery Lifecycle

When a sandboxed dApp misbehaves on pool slot `k`:
1. **Hardware/Wasmtime Trap:**
   - Infinite loop → `Trap::OutOfFuel` (or `Trap::Interrupt` if epoch interruption is enabled)
   - Out-of-bounds write / invalid pointer → `Trap::MemoryOutOfBounds`
   - Panic / denied `memory.grow` → `Trap::UnreachableCodeReached`
2. **Zero-Drop Safe-Mode Actuation:** `QuellDU` immediately emits `LinkAdaptationAction::safe_fallback(&telemetry)` (conservative 3GPP CQI-derived MCS with backoff margin and `STATUS_FALLBACK_SAFE_MODE` flag) so the active cell slot is never dropped.
3. **Isolated Slot Re-Instantiation:** `pool.recover_instance(k)` replaces **only** `instances[k]` from the already-compiled in-memory AOT `Module` (`P50 = 13.24 µs`, `P99 = 49.18 µs`). Co-located UEs on slots `j != k` are never paused or reset.

---

## 5. Alignment with NVIDIA AI Aerial (`cuPHY` / `cuMAC` / `E3`)

| Aerial Component | 6G Timing Budget | Ferricage Counterpart |
| :--- | :--- | :--- |
| `cuPHY` (GPU L1 Baseband) | `500 µs` slot (`30 kHz` SCS) | `wasi_nn_hook.rs` bounded hostcall for future GPU neural RX offload (or direct wiring to **BorrowPHY**) |
| `cuMAC` (L2 MAC Scheduler) | Consumes MCS / beam grant before slot boundary | `LinkAdaptationAction` (`32 B` output within `< 200 µs` dApp budget; measured `P99 = 0.833 µs`) |
| `E3` Real-Time Agent | Streams per-UE CSI/SINR/CQI/HARQ/PRB telemetry | `SlotTelemetry` (`64 B` cache-line packet over lock-free `rtrb` ring buffer) |
