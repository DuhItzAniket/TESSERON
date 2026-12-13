# TESSERON

> **Closing the Sub-250 µs Spatial-to-Semantic Loop in 6G AI-RAN via Memory-Safe Zero-Copy Contracts and Digital-Twin Calibration**  
> Built in **Rust** for the **NVIDIA 6G Developer Program** (`NVIDIA AI Aerial` · `Sionna 2.2.1` · `Aerial ISAC SDK 1.1` · `TensorRT 10/11` · `Wasmtime AOT` · `QUIC RFC 9221`)

---

## Architecture Overview: Six Unified Engines

TESSERON unifies physical-layer neural reception, 3D multi-static ISAC sensing, differentiable ray-tracing digital-twin calibration, deterministic WebAssembly DU control, and TBS-atomic semantic user-plane routing over a single lock-free shared-memory and GPU fabric:

| Engine | Workspace Crate(s) | AI-RAN Class | Core Role |
| :--- | :--- | :--- | :--- |
| **`Zevrik`** | `zevrik-fabric`, `zevrik-e3` | **Substrate (`< 50 ns`)** | 64-byte cache-aligned atomic seqlock telemetry bus, capability-handle zero-copy slab arena, monotonic TAI clock, and NVIDIA Aerial E3 (`SharedMemoryHeader v1.1.0`) `/dev/shm/e3_ran_buffers` bridge. |
| **`Kymara`** | `kymara-phy` | **Class A (`~128 µs`)** | Affine typestate CUDA-Graph + TensorRT 11.5 FP16 multi-profile Neural Receiver (`LoS-Shallow` ↔ `NLoS-DeepRx` ↔ `HighDoppler-DeepRx`), out-of-order 16-stream bitmask harvester, and `< 2 µs` LUT RBIR soft-LLR SINR & HARQ-IR label extractor. |
| **`Kovara`** | `kovara-sdf` | **Class C (`0.9 µs` tap)** | `#![forbid(unsafe_code)]` wait-free comm/ISAC splitter, zero-alloc Radix-2 2D FFT + `NeuralMTI` clutter suppression, $O(1)$ integral-image sub-bin 2D CA-CFAR + `DopplerNetV2`, 3D Gauss-Newton + CRLB multi-target tracker, and 3D Fresnel Time-to-Blockage ($\tau_{\text{TTA}}$, $P_{\text{NLoS}}$) predictor. |
| **`Apsidal`** | `apsidal-sdk`, `apsidal-du` | **Class B (`< 1 µs` AOT)** | Zero-alloc Wasmtime 27 Cranelift AOT (`.cwasm`) DU reflex sandbox with register-local fuel preemption, `< 200 ns` standby spare-instance atomic fault swap, zero-copy `734 KiB` `ZevrikSlotHandle` GPU capability hostcall, and `wasm32::v128` SIMD128 joint grants. |
| **`Oktara`** | `oktara-upf` | **Class D (`0`-alloc Prune/Tile)** | `#![forbid(unsafe_code)]` predictive TBS-atomic hybrid Taylor/L2 semantic tensor pruner, BatchNorm mean-shift compensator, Rate-1/3 TMR-FEC bitmask protector, and `<= 1,280–1,350 B` MTU-tiled TLS 1.3 `quinn` QUIC RFC 9221 unreliable datagram router (`1,400 B` PMTU). |
| **`Collima`** | `collima-twin`, `python/collima_rt` | **Async DTIL (`0`-drop RCU)** | `#![forbid(unsafe_code)]` differentiable 28 GHz Fresnel / NVIDIA Sionna RT 2.2 (`RCSSolver`) EM material residual calibrator, pilotless HARQ-IR site-specific weight forge, and zero-drop multi-generation RCU `.engine`/`.cwasm` hot-swapper. |

Full architectural thesis, mathematical formulation, ABI layouts, and 8-phase execution roadmap: **[`docs/MASTER_BLUEPRINT.md`](docs/MASTER_BLUEPRINT.md)**.  
Predecessor reference dossiers are preserved under **[`docs/legacy_dossiers/`](docs/legacy_dossiers/)**.

---

## Quickstart & Verification

All six **TESSERON** engines (`Zevrik`, `Kymara`, `Kovara`, `Apsidal`, `Oktara`, and `Collima`) compile and verify deterministically on stable Rust (`1.75+`, verified on `1.100.0`):

```bash
# Format & strict lint check (enforces clippy::undocumented_unsafe_blocks = "deny")
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings

# Run all unit, 5 compile_fail DMA doctests, 1M seqlock torture, 3D ISAC, Wasm SIMD/fault-storm, QUIC 15%-loss, 100k-slot RCU & CountingAllocator zero-alloc proofs
cargo test --workspace --release -- --nocapture

# Execute 6-engine 28 GHz Munich truck Fresnel blockage HIL, 6-way knockout ablation, Aerial Sense E3 OTA replay & IEEE vector SVG generation
cargo run --release -p tesseron-bench --bin run_tesseron_ablation -- /tmp/tesseron_benchmarks
python3 scripts/generate_tesseron_figures.py --in-dir /tmp/tesseron_benchmarks --out-dir /tmp/tesseron_benchmarks
```

---

## Roadmap Status

- [x] **Phase 0**: Workspace foundation, `zevrik-fabric` (64B atomic seqlock, capability-handle zero-copy slab arena, `ApsidalReflexGrant` 32B & `OktaraTileHeader` 24B + TMR-FEC bitmask codecs), `zevrik-e3` (`SharedMemoryHeader v1.1.0` SHM adapter), CI, and Google Drive storage hierarchy.
- [x] **Phase 1**: `Kymara` (`kymara-phy` + `python/kymara_models/export_kymara_bank.py`) multi-profile CUDA-Graph + TensorRT 10/11 FP16 Neural PHY (`6/51/273 RB`), 16-stream out-of-order bitmask harvester, 128 KiB FP16 RBIR SINR LUT, 16-process HARQ-IR soft combiner, and 5 `compile_fail` DMA safety proofs.
- [x] **Phase 2**: `Kovara` (`kovara-sdf` + `python/kovara_isac/generate_sionna22_isac.py`) `#![forbid(unsafe_code)]` 3D multi-static ISAC, integral-image sub-bin 2D CA-CFAR, `NeuralMTI` + `DopplerNetV2`, 3D Gauss-Newton + CRLB multi-target tracker, and 3D Fresnel blockage predictor.
- [x] **Phase 3**: `Apsidal` (`apsidal-sdk` + `apsidal-du`) Wasmtime 27 Cranelift AOT (`.cwasm`) DU reflex sandbox, `wasm32::v128` SIMD128 (`i32x4_dot_i16x8`) joint grant policy, zero-copy `734 KiB` `ZevrikSlotHandle` GPU capability hostcall, and `< 200 ns` zero-alloc standby spare-instance fault swap.
- [x] **Phase 4**: `Oktara` (`oktara-upf`) `#![forbid(unsafe_code)]` TBS-atomic hybrid Taylor/L2 semantic tensor pruner, per-task Taylor/BatchNorm mean-shift registry, Rate-1/3 TMR-FEC tile bitmasks, and `1,400 B` PMTU TLS 1.3 `quinn` QUIC RFC 9221 unreliable datagram router.
- [x] **Phase 5**: `Collima` (`collima-twin` + `python/collima_rt/dtil_sionna22_forge.py`) `#![forbid(unsafe_code)]` 28 GHz Fresnel / Sionna 2.2.1 `RCSSolver` EM material & HARQ-IR calibrator (`> 85%` NLoS BLER reduction) and `0 / 100,000` zero-drop RCU `.engine`/`.cwasm` hot-swapper.
- [x] **Phase 6**: `tesseron-bench` (`#![forbid(unsafe_code)]` 4-cell 28 GHz Munich truck Fresnel blockage HIL across `Split-ResNet-18` & `Split-ViT-Tiny`, 6-way Leave-One-Out Knockout Ablation, NVIDIA Aerial Sense E3 `v1.1.0` OTA trace replay, `scripts/generate_tesseron_figures.py`, and turnkey Colab L4/A100 GPU runner `notebooks/tesseron_colab_l4_a100_hil.ipynb`).
- [ ] **Phase 7**: IEEE JSAC / TMC / MobiCom manuscript & NVIDIA 6G Developer Showcase release.
