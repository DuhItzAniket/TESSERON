# BorrowPHY — Cross-Repo Wireframing & Integration Blueprint (for TESSERON)

This document defines **where BorrowPHY sits** in a unified Rust 6G AI-RAN stack alongside **Ferricage**, **GlintSDF**, and **PithRoute**, what data crosses each boundary, and which constraints/gotchas matter when wiring them together in `TESSERON`.

---

## 1. Unified 6G AI-RAN Layering Vision

```mermaid
flowchart TB
    RF["RF Frontend / RU / 5G NR Split 7.2x eCPRI\nComplex OFDM Resource Grid Y + DMRS Pilots"]

    subgraph L1["L1 Physical Layer & Sensing Split (Zero-Copy Shared I/Q)"]
        BPHY["BorrowPHY (L1 Communications PHY)\nzeph-iq SlotPool + clasp-rx TensorRT 11\nI/Q -> Soft LLRs (128 us P50 @ mu=2)"]
        GLINT["GlintSDF (6G ISAC Sensing Data Function)\nZero-Alloc Range-Doppler DSP + ONNX/Sionna RT\nI/Q Reflections -> Target Range/Velocity/RCS"]
    end

    subgraph DU["O-RAN DU Real-Time Control Plane (< 1 ms)"]
        FERRI["Ferricage (Wasmtime AOT dApp Sandbox)\nSub-ms Real-Time AI dApps\nConsumes PHY KPIs -> Emits MCS/Beam/Scheduling Actions"]
    end

    subgraph UP["6G User Plane & Edge Transport"]
        PITH["PithRoute (Semantic 6G UPF & Channel-Adaptive Router)\nConsumes Link Quality / LLR Confidence / Sensing State\nRoutes Semantic Flows & Adapts Edge Paths"]
    end

    RF -->|"Page-locked I/Q grid\n[1, C_in, 14, 12*N_RB]"| BPHY
    RF -.->|"Zero-copy I/Q tap\n(before submit_h2d)" .-> GLINT

    BPHY -->|"Zero-copy &[F16/f32] LLRs\n-> LDPC Decode -> MAC/RLC PDUs"| PITH
    BPHY -->|"Per-slot PHY KPIs\n(P50/P99 latency, drops, LLR confidence, BLER)"| FERRI
    GLINT -->|"ISAC Sensing Metadata\n(UE velocity, Doppler, blockage)"| FERRI
    GLINT -.->|"Mobility / Blockage Context"| PITH
    FERRI -->|"Real-Time Control Actions\n(Engine swap, MCS/profile select, stream depth)"| BPHY
    FERRI -->|"Channel-Adaptive Policy / QoS Hints"| PITH
```

---

## 2. Concrete Integration Surfaces & Handoff Contracts

### A. BorrowPHY ↔ GlintSDF (Shared I/Q Front-End / ISAC Tap)
- **Where to Tap**: Inside `PinnedSlot<'pool>` (`HostPinned` state) **prior to** `slot.submit_h2d(&stream)` — or by feeding the same RU/Fronthaul I/Q frame into both a BorrowPHY `PinnedSlot::as_iq_mut_slice()` and GlintSDF's lock-free sensing ring.
- **Why**: Once `submit_h2d(self)` is called, Rust's affine typestate intentionally forbids host reads/writes on that `PinnedSlot` until synchronization. For simultaneous ISAC (Communications + Sensing on the same OFDM slot), either:
  1. Perform the read-only sensing tap (`slot.as_iq_slice()` / `slot.as_iq_f16_slice()`) **before** calling `submit_h2d`, or
  2. Maintain a dedicated zero-alloc copy/broadcast in the Fronthaul ingestor (8.1 KB for 6 RB FP16 or 137 KB for 51 RB FP16 takes `< 1–5 µs` in L2/L3 cache).
- **Sensing → PHY Synergy**: GlintSDF's Doppler / UE-velocity estimate (`0–30+ m/s`) can inform whether BorrowPHY selects a lightweight low-mobility receiver or the high-mobility DeepRx pilot-correlation engine (`[Re(Y), Im(Y), Re(H_raw), Im(H_raw)]`).

### B. BorrowPHY ↔ Ferricage (Real-Time O-RAN DU dApp Control Loop)
- **BorrowPHY → Ferricage (Telemetry Export, `< 1 ms` cadence)**:
  - Every `CompletedOutput<'pool>` provides exact per-slot `latency: Duration`, `stream_idx: usize`, `slot.seq()`, plus pipeline-level `frames_submitted()`, `frames_completed()`, `frames_dropped()`.
  - From `slot.as_llr_slice()` / `slot.as_llr_f16_slice()`, compute lightweight per-slot **mean `|LLR|`** (soft-bit reliability proxy for effective SINR/BLER without waiting for LDPC) and pass as a flat `#[repr(C)]` struct across the Wasmtime host boundary into a Ferricage dApp.
- **Ferricage → BorrowPHY (Control Actions)**:
  - **Stream Concurrency / Profile Adaptation**: Switch between low-latency `S=1` (`268 µs` compact / `447 µs` 20 MHz FP16) and peak-throughput `S=2–4` (`4,286 slots/s` compact / `4,019 slots/s` 20 MHz FP16) depending on traffic load.
  - **Model / Engine Hot-Swap**: Pre-load multiple `NeuralRxEngine` instances (e.g., QPSK / 16-QAM / 64-QAM or low-Doppler vs. 30 m/s CDL-C DeepRx) at startup and route incoming slots to the matching `TripleBufferedPipeline` with zero runtime allocations.
  - **Open-Loop Overload Signal**: When `SubmitOutcome::FrameDropped { seq }` fires under $\mu=2$ bursts, Ferricage dApps can immediately trigger PRB/MCS backoff on the next TTI.

### C. BorrowPHY ↔ PithRoute (L1 Link Quality & Decoded Payload → Semantic UPF)
- **Data Path**: `CompletedSlot::as_llr_slice()` → 5G NR LDPC decoder → Transport Block (MAC/RLC/PDCP) → PithRoute User Plane packet ingestion.
- **Cross-Layer Channel-State Feedback**: BorrowPHY's per-slot LLR confidence (`mean(|LLR|)`), instantaneous deadline margin (`budget_us - latency_us`), and drop rate give PithRoute real-time L1 channel-quality signals to dynamically steer high-priority semantic flows or adapt compression/FEC redundancy before TCP/QUIC packet loss occurs.

---

## 3. Cargo Workspace Embedding Guide

BorrowPHY is designed to drop cleanly into a unified `TESSERON` Cargo workspace:

1. **Zero Dependency Bloat**: `zeph-iq`, `clasp-rx`, and `borrow-phy-core` depend on **zero external crates** (pure `std` + `core`). They will never cause `semver`, `tokio`, `serde`, or `bindgen` version collisions with `Ferricage` (Wasmtime), `GlintSDF` (ORT), or `PithRoute`.
2. **Recommended Workspace Dependency Layout**:
   ```toml
   [dependencies]
   zeph-iq = { path = "../BorrowPHY/crates/zeph-iq", default-features = false, features = ["mock-gpu"] }
   clasp-rx = { path = "../BorrowPHY/crates/clasp-rx", default-features = false, features = ["mock-gpu"] }
   borrow-phy-core = { path = "../BorrowPHY/crates/borrow-phy-core", default-features = false, features = ["mock-gpu"] }
   ```
   Flip `features = ["cuda-trt"]` at the top-level `TESSERON` binary/crate to enable real NVIDIA GPU execution across all three crates simultaneously.
3. **Thread-Safety / Ownership Notes for Multi-Threaded `TESSERON` Runtime**:
   - `SlotPool` uses lock-free `SpscIndexRing` (designed for single-producer acquire / single-consumer return or single-threaded event-loop orchestration). If `TESSERON` acquires/releases slots from multiple producer threads concurrently, wrap or upgrade `SpscIndexRing` to MPMC or assign one `SlotPool` per DU worker thread (preferred in DPDK/RAN thread-per-core architectures to eliminate cross-core cache bouncing!).
   - `ExecutionContext<'engine>` is intentionally `!Sync` (`PhantomData<Cell<()>>`) because TensorRT `IExecutionContext` is not thread-safe for concurrent `enqueueV3` calls — allocate one `ExecutionContext` per `CudaStream` (as `TripleBufferedPipeline` already does).
   - `NeuralRxEngine` (`ICudaEngine`) can be shared across multiple `ExecutionContext<'engine>` instances on different streams.

---

## 4. Real-Hardware Constraints & Gotchas (Learned on NVIDIA A100 + TensorRT 11.5)

Keep these hard-won systems lessons in mind when building `TESSERON`:

1. **TensorRT 11.5 Removed `--fp16` & `EXPLICIT_BATCH`**: Always export FP16 models as natively typed FP16 ONNX graphs and compile with `trtexec --stronglyTyped`.
2. **Use `BatchNorm2d`, Not `LayerNormalization`**: TensorRT folds `BatchNorm2d` into `Conv2D` weights; `LayerNormalization` spawns separate elementwise/reduction kernels that more than double 6 RB FP16 slot latency (`271 µs` vs. `128.1 µs`).
3. **Sionna 2.x Default Backend**: Recent Sionna (`sionna.phy`) runs on PyTorch CUDA tensors (`PanelArray` moved to `sionna.phy.channel.tr38901`); call `.detach().cpu().numpy()` before exporting numpy arrays or binary test vectors.
4. **Open-Loop vs. Closed-Loop Latency Accounting**: Always use `try_submit_open_loop` / `try_submit_open_loop_f16` (passing the *scheduled* TTI arrival `Instant`) when simulating real-time RAN arrivals to prevent coordinated omission.
5. **Latency Budget Allocation for Combined `TESSERON` Pipeline**:
   - Under **5G NR $\mu=2$ (`250 µs` slot)**: BorrowPHY BatchNorm-FP16 takes **`128.1 µs` P50 (`183.5 µs` Max)** on 6 RB, leaving **`~66–122 µs`** of headroom for Fronthaul ingest + Ferricage dApp decision + GlintSDF tap + LDPC handoff.
   - Under **5G NR $\mu=1$ (`500 µs` slot)**: BorrowPHY FP16 on full **20 MHz (`51rb`, 4 RX)** takes **`447.2 µs` P50 (`462.6 µs` P99)** at `S=1`, leaving `~37–53 µs` headroom on a single stream (or use `S=2–4` pipelining for `4,019 slots/s` = `137.74 Mbps` aggregate throughput).
   - Under **100 MHz Wideband (`273rb`, 4 RX, 64-QAM)**: `S=1` FP16 takes `1.36 ms`, `S=3` achieves **`226.54 Mbps`** coded throughput (`823.2 slots/s`) — suitable for `µ=0` (`1 ms` pipelined) or multi-GPU/MIG cell-sector partitioning.
