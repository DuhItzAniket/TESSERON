# TESSERON — Finalized Six-Engine Roster & Google Drive Storage Index

## 1. Finalized Engine & Framework Mapping

| Reserved Name | Workspace Crate(s) | AI-RAN Timing Class | Predecessor Lineage | Architectural Role in TESSERON |
| :--- | :--- | :--- | :--- | :--- |
| **`Zevrik`** | `zevrik-fabric`, `zevrik-e3` | **Substrate (`< 50 ns` SHM)** | *New Unifying Bus* | 64-byte cache-aligned multi-writer/wait-free-reader atomic seqlock table, capability-handle zero-copy slab arena, monotonic TAI clock, and NVIDIA Aerial E3 (`SharedMemoryHeader v1.1.0`) ring adapter. |
| **`Kymara`** | `kymara-phy` | **Class A (`~128 µs` slot)** | Evolved from `BorrowPHY` | Affine typestate CUDA-Graph + TensorRT 11.5 FP16 multi-profile Neural Receiver (`LoS-Shallow` ↔ `NLoS-DeepRx` across `6/51/273 RB`), out-of-order stream harvester, and `< 2 µs` RBIR soft-LLR SINR & HARQ-IR label extractor. |
| **`Kovara`** | `kovara-sdf` | **Class C (`0.9 µs` tap)** | Evolved from `GlintSDF` | Wait-free DMRS/SRS echo splitter, zero-alloc 2D Range-Doppler FFT + parabolic sub-bin CA-CFAR, `NeuralMTI` clutter suppression, 3D damped Gauss-Newton + Hungarian multi-target tracker, and Fresnel Time-to-Blockage ($\tau_{\text{TTA}}$, $P_{\text{NLoS}}$) predictor. |
| **`Apsidal`** | `apsidal-sdk`, `apsidal-du` | **Class B (`0.83 µs` P99)** | Evolved from `Ferricage` | Zero-alloc Wasmtime Cranelift AOT DU reflex sandbox with register-local fuel preemption, `< 200 ns` pre-warmed spare-instance atomic fault swap, capability-handle GPU dispatch, and `wasm32::v128` SIMD joint grants. |
| **`Oktara`** | `oktara-upf` | **Class D (`10–17 µs` prune)** | Evolved from `PithRoute` | Predictive TBS-atomic hybrid Taylor/L2 semantic tensor pruner, BatchNorm mean-shift compensator, and `<= 1,350 B` MTU-tiled QUIC RFC 9221 unreliable datagram router with Rate-1/3 TMR-FEC protected tile bitmasks. |
| **`Collima`** | `collima-twin`, `python/collima_rt` | **Async DTIL (`50 ms–1 s`)** | *New 2026 DTIL Forge* | Differentiable NVIDIA Sionna RT 2.2 (`Mitsuba 3.9` + `Dr.Jit 1.5` + `RCSSolver`) EM material residual calibrator & HARQ-driven site-specific weight forge with zero-drop RCU `.engine` / `.cwasm` hot-swap. |

---

## 2. Google Drive Storage Hierarchy (`TESSERON/`)

| Path in Google Drive | Drive Folder / File ID | Purpose |
| :--- | :--- | :--- |
| **`TESSERON/`** *(Root)* | `1KNJJpd4C9avI6u32XMaK5fKo4Fe8beDX` | Primary persistent storage lake for TESSERON |
| **`TESSERON/docs/`** | `1O0_C6HfWlajtAIVCpmjQTgBclCzCVaJv` | Architecture blueprints, ABI specifications, and roster index |
| **`TESSERON/build_cache/`** | `1jCvzIMMP9kAaXpRtE4loCCQLQizGw80a` | `sccache`, precompiled `.cwasm` guests, and Python wheels for `< 15 s` Colab incremental builds |
| **`TESSERON/scenes_and_ota/`** | `1644PDdBqj6ZFyNYotFjnewrovtje1e8_` | 3D Sionna RT 2.2 Munich dynamic truck/UAV XML scenes & NVIDIA Aerial Sense Hugging Face OTA caches |
| **`TESSERON/datasets/`** | `1QY9J0YMnbj0xqqAZoMlMXtl6NrGrHfwu` | Co-registered 4-cell dynamic Fresnel blockage `.tesseron.bin` replay traces |
| **`TESSERON/engines/`** | `18SNtMo1CDBKmVyqAyHp0iNE652DrEUdQ` | SM-tagged serialized TensorRT engines (`*.sm75.engine`, `*.sm89.engine`, `*.sm80.engine`) |
| **`TESSERON/benchmarks/`** | `1Vl42f32RxfqeXtAX6cmtkMYKsRLjvlsl` | Open-loop `hdrhistogram` CSVs, Nsight Systems traces, 6-way knockout ablations, and vector `.svg` figures |
| **`TESSERON/paper/`** | `1tXyPKIoDT1EQYW4C0iXD9iCTmlyoq285` | Private Overleaf research manuscript (`main.tex`), BibTeX (`references.bib`), and 300-DPI rasterized figures |
