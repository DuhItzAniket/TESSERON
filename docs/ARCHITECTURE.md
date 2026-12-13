# TESSERON — Deep Architecture & Binary ABI Specification

![TESSERON Six-Engine Closed-Loop Architecture](../assets/tesseron_architecture.svg)

## 1. Multi-Timescale Execution Model

TESSERON decomposes the 6G AI-RAN base-station and edge user plane into **four real-time execution classes** plus **one asynchronous calibration loop**, connected exclusively through lock-free shared-memory structures (`Zevrik`):

| Engine | Crate(s) | Execution Class | Memory-Safety Policy | Median Latency (Release LTO) | Primary Responsibility |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`Zevrik`** | `zevrik-fabric`, `zevrik-e3` | Cross-Layer Substrate | Audited minimal `unsafe` (`undocumented_unsafe_blocks = "deny"`) | `< 50 ns` seqlock / `5.06 µs` E3 OTA | 64-byte odd/even atomic seqlock table, 64-bit capability-handle slab arena, TAI monotonic clock, and NVIDIA Aerial E3 `v1.1.0` SHM ring. |
| **`Kymara`** | `kymara-phy` | **Class A** (Inline L1 PHY) | Affine typestates + 5 `compile_fail` DMA proofs | `164.46 µs` (PHY + RBIR + HARQ) | Multi-profile TensorRT FP16 + CUDA Graph Neural Receiver (`LoS-Shallow` ↔ `NLoS-DeepRx` ↔ `HighDoppler`), 16-stream bitmask harvest, 128 KiB F16 RBIR SINR LUT, and 16-process HARQ-IR soft combiner. |
| **`Kovara`** | `kovara-sdf` | **Class C** (Parallel ISAC) | **`#![forbid(unsafe_code)]`** | `0.28 µs` tap (`~350 µs` async CPI) | Wait-free comm/ISAC splitter, zero-alloc Radix-2 2D FFT + `NeuralMTI`, $O(1)$ summed-area 2D CA-CFAR + parabolic sub-bin interpolation, `DopplerNetV2`, 3D Gauss-Newton + CRLB tracker, and 3D Fresnel predictor. |
| **`Apsidal`** | `apsidal-sdk`, `apsidal-du` | **Class B** (DU Reflex Control) | `#![no_std]` guest + AOT pooling host | `0.85 µs` (`174 ns` fault swap) | Wasmtime 27 Cranelift `.cwasm` AOT pool, `wasm32::v128` `i32x4_dot_i16x8` joint policy, register-local fuel bound, zero-copy `734 KiB` GPU capability hostcall, and $O(1)$ standby spare-instance swap. |
| **`Oktara`** | `oktara-upf` | **Class D** (Semantic UPF) | **`#![forbid(unsafe_code)]`** | `19.25 µs` prune+tile (`0.44 ms` P99) | Predictive TBS-atomic hybrid Taylor/L2/Pre-Blockage channel pruner, BatchNorm mean-shift compensator (`54.23×` lower deep-fade MSE), Rate-1/3 TMR-FEC tile masks, and `1,400 B` PMTU TLS 1.3 `quinn` QUIC RFC 9221 router. |
| **`Collima`** | `collima-twin`, `python/collima_rt` | **Async DTIL** (Digital Twin) | **`#![forbid(unsafe_code)]`** | `0 / 802,048` RCU drops | ITU-R P.2040-3 28 GHz Fresnel & NVIDIA Sionna 2.2.1 (`RCSSolver`) damped Gauss-Newton EM material + pilotless HARQ-IR calibrator and multi-generation zero-drop RCU `.engine`/`.cwasm` hot-swapper. |

---

## 2. Exact `#[repr(C)]` Binary Wireframe Contracts (`zevrik-fabric`)

### 2.1 `ZevrikLinkState` (`64 Bytes`, `#[repr(C, align(64))]`)
Occupies exactly **one 64-byte CPU cache line** per active UE/PDU session inside an open-addressed power-of-two table (`ZevrikStateTable`). Concurrent partial writers (`Kymara` PHY updating RBIR SINR/HARQ vs. `Kovara` ISAC updating 3D coordinates and Fresnel $\tau_{\text{TTA}}$) execute read-modify-write closures under per-bucket odd/even sequence counters without clobbering orthogonal fields, while `Apsidal` and `Oktara` execute wait-free `Acquire` seqlock reads in `< 50 ns` with `0` torn reads across `1,000,000` concurrent updates.

| Byte Offset | Field | Type | Description |
| :--- | :--- | :--- | :--- |
| `0..8` | `seq_gen` | `AtomicU64` | Odd during writer mutation; even upon `Release` completion. |
| `8..16` | `session_id` | `u64` | Exact 64-bit UE / PDU session identifier (open-addressed probe). |
| `16..24` | `slot_id` | `u64` | Monotonic 5G/6G TTI slot index. |
| `24..26` | `rbir_sinr_centidb` | `i16` | Instantaneous `Kymara` RBIR mutual-information effective SINR (`0.01 dB`). |
| `26..28` | `sinr_ewma_centidb` | `i16` | Exponentially weighted SINR estimate (`0.01 dB`). |
| `28..30` | `doppler_hz_u16` | `u16` | `Kovara` sub-bin Doppler shift magnitude (`Hz`). |
| `30..32` | `tta_blockage_ms` | `u16` | Predicted 3D Fresnel Time-to-Blockage (`0xFFFF` = unobstructed LoS). |
| `32..34` | `p_nlos_q15` | `u16` | Predicted NLoS diffraction probability in Q0.15 (`0..32767`). |
| `36..40` | `next_tbs_bytes` | `u32` | Granted next-slot 3GPP Transport Block Size capacity in bytes. |
| `40..46` | `pos_xyz_dm` | `[i16; 3]` | `Kovara` 3D Cartesian target/UE position in decimeters (`±3.27 km`). |
| `46..52` | `active_mcs`, `active_beam`, `harq_rv_ack`, `target_class`, `engine_profile`, `flags` | `6 × u8` | Active L1/L2 modulation, 64-beam index, HARQ ACK/RV bitfield, micro-Doppler class, and `Kymara` profile ID. |
| `52..56` | `bler_ewma_q16`, `prb_load_q8`, `slice_5qi` | `u16, u8, u8` | Coded BLER EWMA, cell PRB utilization, and 5G/6G QoS identifier. |
| `56..64` | `tai_timestamp_ns` | `u64` | Monotonic TAI nanosecond timestamp. |

### 2.2 `ZevrikSlotHandle` (`16 Bytes` / Two `u64` Wasm Registers)
Packs `(slot_idx: u32, generation: u32, len_bytes: u32, payload_kind: u16, flags: u16)` into two 64-bit WebAssembly registers `(r0, r1)`. When `Apsidal` invokes a third-party Wasm reflex dApp, wideband `273 RB` OFDM I/Q grids (`734,208 B`) remain pinned in `ZevrikArena` while the guest inspects metadata and invokes `apsidal_gpu::dispatch_kymara_slot(r0, r1, profile_id)`. Stale or forged handles fail `generation` epoch comparison deterministically with zero memory unsafety.

### 2.3 `ApsidalReflexGrant` (`32 Bytes`, `#[repr(C, align(32))]`)
Emitted every slot by the Wasm SIMD128 guest (or synthesized in `< 200 ns` by `ApsidalReflexGrant::safe_fallback` if a rogue dApp traps on fuel, OOB memory, or corrupt CRC-16-CCITT):
- Commands `Kymara` (`kymara_engine_id`: `0 = LoS_Shallow`, `1 = NLoS_DeepRx`, `2 = HighDoppler_DeepRx`),
- Commands L1/L2 MAC (`mcs_index`, `beam_index`, `tx_power_delta_halfdb`), and
- Commands `Oktara` (`oktara_policy_id`, `target_pruning_bps`, `granted_tbs_bytes`), protected by trailing `crc16_ccitt: u16`.

### 2.4 `OktaraTileHeader` (`24 Bytes` + Rate-1/3 TMR-FEC Channel Mask)
Slices sparse `[1, C, H, W]` FP16 activation tensors into independent channel-group tiles (`<= 1,280 B` payload, strictly inside a `1,400 B` QUIC RFC 9221 PMTU envelope without IP fragmentation). The local tile bitmask and 2-byte FP16 BatchNorm `mean_shift` scalar are protected by Rate-1/3 Triple-Modular-Redundancy (TMR) majority voting plus CRC-16, preventing `POPCNT` channel-index desynchronization under residual bit errors and `15%` packet drops.

---

## 3. Compile-Time & Runtime Verification Gates

1. **Affine DMA Typestate Proofs (`crates/kymara-phy/src/lib.rs`)**: Five `compile_fail` rustdoc tests prove that `rustc` statically rejects: (i) mutating host I/Q buffers during H2D DMA, (ii) dropping `KymaraSlotPool` while a slot is in flight, (iii) reading soft LLRs before D2H completion, (iv) double-submitting an affine slot across two CUDA streams, and (v) destroying a TensorRT engine while an execution context borrows it.
2. **Thread-Isolated Zero-Allocation Proofs (`CountingAllocator`)**: Eight integration suites wrap `std::alloc::System` with a thread-local armed `#[global_allocator]` counter, proving literally `0` heap allocations on the real-time worker thread across `50,000` `Zevrik` TTIs, `10,000` `zevrik-e3` SHM slot ingestions, `10,000` `Kymara` multi-profile slots, `50` 4-cell 3D `Kovara` CPIs, `10,000` `Apsidal` SIMD + `200` spare-swap ticks, `5,000` `Oktara` 32 KiB tensor prune/tile/reconstruct frames, and `100,000` `Collima` RCU bundle loads.
