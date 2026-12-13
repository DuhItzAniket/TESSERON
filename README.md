# TESSERON

> **Closing the Sub-250 µs Spatial-to-Semantic Loop in 6G AI-RAN via Memory-Safe Zero-Copy Contracts and Digital-Twin Calibration**  
> Built in **Rust** for the **NVIDIA 6G Developer Program** (`NVIDIA AI Aerial` · `Sionna 2.2.1` · `Aerial ISAC SDK 1.1` · `TensorRT 10/11` · `Wasmtime AOT` · `QUIC RFC 9221`)

---

## Architecture Overview: Six Unified Engines

TESSERON unifies physical-layer neural reception, 3D multi-static ISAC sensing, differentiable ray-tracing digital-twin calibration, deterministic WebAssembly DU control, and TBS-atomic semantic user-plane routing over a single lock-free shared-memory and GPU fabric:

| Engine | Workspace Crate(s) | AI-RAN Class | Core Role |
| :--- | :--- | :--- | :--- |
| **`Zevrik`** | `zevrik-fabric`, `zevrik-e3` | **Substrate (`< 50 ns`)** | 64-byte cache-aligned atomic seqlock telemetry bus, capability-handle zero-copy slab arena, monotonic TAI clock, and NVIDIA Aerial E3 (`SharedMemoryHeader v1.1.0`) `/dev/shm/e3_ran_buffers` bridge. |
| **`Kymara`** | `kymara-phy` *(Phase 1)* | **Class A (`~128 µs`)** | Affine typestate CUDA-Graph + TensorRT 11.5 FP16 multi-profile Neural Receiver (`LoS-Shallow` ↔ `NLoS-DeepRx`) + vectorized RBIR soft-LLR SINR & HARQ-IR label extraction. |
| **`Kovara`** | `kovara-sdf` *(Phase 2)* | **Class C (`0.9 µs` tap)** | Wait-free DMRS/SRS sensing splitter, zero-alloc 2D Range-Doppler FFT + sub-bin CA-CFAR, `NeuralMTI`, 3D Gauss-Newton tracker, and Fresnel Time-to-Blockage ($\tau_{\text{TTA}}$, $P_{\text{NLoS}}$) predictor. |
| **`Apsidal`** | `apsidal-sdk`, `apsidal-du` *(Phase 3)* | **Class B (`0.83 µs` P99)** | Zero-alloc Wasmtime Cranelift AOT DU reflex sandbox with register-local fuel metering, `< 200 ns` spare-instance atomic fault swap, GPU handle dispatch, and `wasm32::v128` SIMD joint grants. |
| **`Oktara`** | `oktara-upf` *(Phase 4)* | **Class D (`10–17 µs`)** | Predictive TBS-atomic hybrid Taylor/L2 semantic tensor pruner, BatchNorm mean-shift compensator, and `<= 1,350 B` MTU-tiled QUIC RFC 9221 unreliable datagram router. |
| **`Collima`** | `collima-twin`, `python/collima_rt` *(Phase 5)* | **Async DTIL (`50 ms–1 s`)** | Differentiable NVIDIA Sionna RT 2.2 (`Mitsuba 3.9` + `Dr.Jit 1.5` + `RCSSolver`) EM material residual calibrator & HARQ-driven site-specific weight forge with zero-drop RCU hot-swap. |

Full architectural thesis, mathematical formulation, ABI layouts, and 8-phase execution roadmap: **[`docs/MASTER_BLUEPRINT.md`](docs/MASTER_BLUEPRINT.md)**.  
Predecessor reference dossiers are preserved under **[`docs/legacy_dossiers/`](docs/legacy_dossiers/)**.

---

## Quickstart & Verification (Zero External Dependencies)

Phase 0 (`zevrik-fabric` + `zevrik-e3`) compiles on stable Rust (`1.75+`, verified on `1.100.0`) with **zero external crates.io dependencies**:

```bash
# Format & strict lint check (enforces clippy::undocumented_unsafe_blocks = "deny")
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings

# Run all unit, multi-threaded seqlock torture, E3 SHM loopback & CountingAllocator zero-alloc proofs
cargo test --workspace --release -- --nocapture
```

---

## Roadmap Status

- [x] **Phase 0**: Workspace foundation, `zevrik-fabric` (64B atomic seqlock, capability-handle zero-copy slab arena, `ApsidalReflexGrant` 32B & `OktaraTileHeader` 24B + TMR-FEC bitmask codecs), `zevrik-e3` (`SharedMemoryHeader v1.1.0` SHM adapter), CI, and Google Drive storage hierarchy.
- [ ] **Phase 1**: `Kymara` multi-profile CUDA-Graph + TensorRT 11.5 FP16 Neural PHY (`6/51/273 RB`).
- [ ] **Phase 2**: `Kovara` 3D multi-static ISAC, sub-bin CA-CFAR, `NeuralMTI`, and Fresnel blockage predictor.
- [ ] **Phase 3**: `Apsidal` `< 200 ns` spare-slot fault swap, GPU handle bridge, and `v128` SIMD Wasm reflex dApp.
- [ ] **Phase 4**: `Oktara` TBS-atomic hybrid Taylor/L2 pruner & MTU-tiled `quinn` QUIC RFC 9221 UPF.
- [ ] **Phase 5**: `Collima` Sionna 2.2.1 `RCSSolver` DTIL calibrator & zero-drop RCU `.engine`/`.cwasm` hot-swap.
- [ ] **Phase 6**: End-to-end Colab L4/A100 Munich Fresnel blockage & Aerial Sense OTA HIL evaluation.
- [ ] **Phase 7**: IEEE JSAC / TMC / MobiCom manuscript & NVIDIA 6G Developer Showcase release.
