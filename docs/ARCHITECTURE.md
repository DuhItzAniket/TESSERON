# TESSERON v2.0.0 — Deep Architecture, Dual-Plane Interfaces & Formal Verification

![TESSERON v2.0 Six-Engine Closed-Loop Architecture](../assets/tesseron_architecture.svg)

## 1. Multi-Timescale Execution Model & Five-Repository Unification

TESSERON unifies four production-hardened standalone 6G engines (**`BorrowPHY v3.0.1`**, **`GlintSDF v1.0.0`**, **`Ferricage v2.0.0`**, **`PithRoute v2.0.1`**) over a formally verified lock-free shared-memory substrate (**`Zevrik`**) and differentiable digital twin (**`Collima`**) into a single **3GPP FR2 `28 GHz` $\mu = 2$ (`100 MHz = 132 RB`, `250.0 µs` slot)** closed loop:

| Engine | Crate(s) | Execution Class | Memory-Safety & Verification Policy | Verified Latency (`--release` LTO) | Primary Responsibility |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`Zevrik`** | `zevrik-fabric`, `zevrik-e3` | Cross-Layer Substrate | Audited minimal `unsafe` · **Miri Tree Borrows + Loom** (`0` UB) | `< 50 ns` seqlock / `3.82 µs` `.e3trace` OTA | Boehm MSPC-2012 fenced 64 B atomic seqlock (`ZevrikAtomicSlot`), `Box<[UnsafeCell<AlignedBlock>]>` capability arena, TAI clock, and all-atomic NVIDIA Aerial E3 `v1.1.0` SHM ring. |
| **`Kymara`** *(BorrowPHY)* | `kymara-phy` | **Class A** *(Inline L1 PHY)* | Affine typestates (`5` `compile_fail`) + **Miri** MPMC ring | `92.5 µs` A100 Graph (`6 RB`) / `126.8 µs` GPU + `32.3 µs` Host (`132 RB`) | Affine DMA FSM (`Pinned → InFlight → Completed`), Vyukov bounded MPMC `LockFreeIndexRing`, panic-free O-RAN Split 7.2x `eCPRI BFP9`, multi-profile TRT 11.5 FP16 Neural RX, exact Gray-$M$-QAM $\Psi_M^{-1}$ RBIR LUT, layered 5G QC-LDPC + 16-proc HARQ-IR. |
| **`Kovara`** *(GlintSDF)* | `kovara-sdf` | **Class C** *(Parallel 3D ISAC)* | **`#![forbid(unsafe_code)]`** + `CountingAllocator` (`0` allocs) | `0.35 µs` comm isolation (`25×` storm) / `0.88 µs` Zevrik commit | Wait-free `rtrb` splitter, `NaN`/`±Inf` RF sanitizer (`is_finite_valid`), reciprocal OFDM pilot IFFT, $O(1)$ SAT 2D CA-CFAR + `60 KiB` Micro-Doppler CNN, Rel-19 monostatic+3-bistatic 3D FIM-EKF (`16`-slot = `4.0 ms` half-slot SRS CPI), and ITU-R P.526-15 oriented 3D box Fresnel predictor. |
| **`Apsidal`** *(Ferricage)* | `apsidal-sdk`, `apsidal-du` | **Class B** *(DU Reflex Sandbox)* | `#![no_std]` guest + **`Wasmtime 51.0.2`** (`0` CVEs) | `1.45 µs` P50 (`1.50 µs` P99 SIMD128) / `< 400 ns` spare swap | Cranelift `.cwasm` AOT pool, `max_wasm_stack(64 KiB)`, `wasm32::v128` (`i32x4_dot_i16x8`) joint grants, integer Q10 TS 38.214 TBS, `checked_add` guest pointer guard (`WASI_NN_ERR_BOUNDS = -1`), 5-vector rogue containment (`200/200`, `0` allocs). |
| **`Oktara`** *(PithRoute)* | `oktara-upf` | **Class D** *(Semantic UPF)* | **`#![forbid(unsafe_code)]`** + `CountingAllocator` (`0` allocs) | `25.77 µs` active-frame prune+tile (`0.78 ms` P99 delivery) | Dual-Plane **N3** (`3GPP TS 29.281 GTP-U/QFI + TS 29.244 PFCP` + INT8 Lagrangian R-D + optional UDP-Lite/RLC-UM tolerant bitmask decode) & **N6** (`mTLS 1.3 WebPkiClientVerifier QUIC RFC 9221` + 0-RTT cross-tile XOR erasure parity + BatchNorm mean-shift). |
| **`Collima`** | `collima-twin`, `python/collima_rt` | **Async DTIL** *(Digital Twin)* | **`#![forbid(unsafe_code)]`** + `0`-drop RCU | `0 / 802,048` RCU drops (`123 ns` bank swap) | ITU-R P.2040-3 28 GHz Fresnel & NVIDIA Sionna `2.2.1` (`RCSSolver`) damped Gauss-Newton EM material + pilotless post-HARQ-IR calibrator (`0.8207 → 0.0067 dB`) and single cross-layer atomic RCU epoch coordinator. |

---

## 2. Clean 3GPP Interface & Trust-Boundary Separation

1. **O-RAN Split 7.2x Fronthaul (O-RU → `Kymara`)**: Panic-free **eCPRI U-Plane BFP9** parser (`parse_ecpri_bfp9_into_f16`) rejecting truncated/malformed packets without panicking.
2. **Intra-DU Real-Time Bus (`Zevrik`)**: Single-cache-line `64 B` (`#[repr(C, align(64))]`) Boehm-fenced odd/even atomic seqlock (`ZevrikAtomicSlot`, `[AtomicU64; 8]`) paired with `Box<[UnsafeCell<AlignedBlock>]>` generation-tagged capability handles (`ZevrikSlotHandle`, 16 B packed into two `u64` Wasm registers).
3. **Aerial E3 Northbound SHM (`zevrik-e3`)**: All-atomic `E3SharedMemoryHeader` (`NVE3SHM1`, `v1.1.0`) with explicit `E3_SHM_STATE_READY` handshake and `AtomicU64` word-level payload transfers (Miri Tree Borrows verified with `0` data-race UB).
4. **3GPP N3 Interface (gNB-DU → `Oktara` UPF, Trusted Operator Core)**: Zero-copy **3GPP TS 29.281 GTP-U** (TEID + TS 38.415 6-bit QFI) + **TS 29.244 PFCP (`PDR → FAR → QER`)** forwarding table. Under optional **RLC-UM / UDP-Lite (RFC 3828)** residual-BER pass-through, symmetric per-channel **INT8 quantization + Rate-1/3 TMR-FEC + `reconstruct_int8_to_f16_tolerant`** eliminates IEEE 754 FP16 exponent explosions.
5. **3GPP N6 Interface (`Oktara` UPF → Edge Inference Server, Zero-Trust IP Backhaul)**: **mTLS 1.3 (`WebPkiClientVerifier`) QUIC RFC 9221** unreliable datagrams (`<= 1,280 B` PMTU) with X.509 client-cert $\leftrightarrow$ `session_id` ACL enforcement, bounded `max_inflight_frames` DoS caps, `u128` duplicate-`tile_idx` replay bitmaps, **0-RTT cross-tile XOR erasure parity**, and BatchNorm mean-shift egress reconstruction.

---

## 3. Exact `#[repr(C)]` Binary Wireframe Contracts

### 3.1 `ZevrikLinkState` (`64 Bytes`, `#[repr(C, align(64))]`)
Stored as `[AtomicU64; 8]` inside `ZevrikAtomicSlot` to eliminate torn non-atomic reads under C++11/Rust weak memory models (Boehm MSPC 2012):
- `0..8`: `seq_gen: AtomicU64` (odd during mutation, even on `Release` publish)
- `8..16`: `session_id: u64` | `16..24`: `slot_id: u64`
- `24..26`: `rbir_sinr_centidb: i16` | `26..28`: `sinr_ewma_centidb: i16` | `28..30`: `doppler_hz_u16: u16`
- `30..32`: `tta_blockage_ms: u16` (`0xFFFF` = clear LoS) | `32..34`: `p_nlos_q15: u16` (`0..32767`)
- `36..40`: `next_tbs_bytes: u32` (3GPP TS 38.214 §5.1.3.2 granted bytes)
- `40..46`: `pos_xyz_dm: [i16; 3]` | `46..52`: `active_mcs`, `active_beam`, `harq_rv_ack`, `target_class`, `engine_profile`, `flags`
- `52..56`: `bler_ewma_q16`, `prb_load_q8`, `slice_5qi` | `56..64`: `tai_timestamp_ns: u64`

### 3.2 `ApsidalReflexGrant` (`32 Bytes`, `#[repr(C, align(32))]`)
Deterministic integer Q10 grant emitted every slot by `#![no_std]` `wasm32::v128` guest (or `< 400 ns` `safe_fallback` on any rogue trap), protected by trailing `crc16_ccitt: u16`, commanding `kymara_engine_id` (`LoS_Shallow`/`NLoS_DeepRx`/`HighDoppler`), `mcs_index`, `beam_index`, `tx_power_delta_halfdb`, `oktara_policy_id`, `target_pruning_bps`, and `granted_tbs_bytes`.

---

## 4. Three-Layer Formal Verification Stack

1. **Compile-Time**: `rustc` affine DMA typestate proofs (`5/5` `compile_fail` doctests in `crates/kymara-phy/src/lib.rs`), `#![forbid(unsafe_code)]` on 4 crates (`kovara-sdf`, `oktara-upf`, `collima-twin`, `tesseron-bench`), and workspace-wide `clippy::undocumented_unsafe_blocks = "deny"`.
2. **Dynamic & Exhaustive Concurrency Verification**: **Miri Tree Borrows** (`-Zmiri-tree-borrows -Zmiri-preemption-rate=0.05`) across `zevrik-fabric`, `zevrik-e3`, and `kymara-phy` (`LockFreeIndexRing` 4-thread MPMC test), **Loom** exhaustive atomic permutation checking (`RUSTFLAGS="--cfg loom"`), and **8 thread-isolated `CountingAllocator`** binaries asserting `0` real-time heap allocations.
3. **Zero-Day Supply-Chain Hardening**: `Wasmtime 51.0.2` (`0` CVEs across `186` locked crates), `rustsec/audit-check@v2` in CI, and machine-readable SPDX 2.3 SBOM ([`docs/security/sbom.spdx.json`](security/sbom.spdx.json)).
