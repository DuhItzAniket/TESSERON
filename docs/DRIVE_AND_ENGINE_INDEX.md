# TESSERON v2.0.0 — Finalized Six-Engine Roster & Google Drive Storage Index

## 1. Finalized Engine & Five-Repository Ecosystem Mapping

| Reserved Name | Workspace Crate(s) | AI-RAN Timing Class | Companion Repo (`v2026`) | Architectural Role in TESSERON v2.0.0 |
| :--- | :--- | :--- | :--- | :--- |
| **`Zevrik`** | `zevrik-fabric`, `zevrik-e3` | **Substrate (`< 50 ns` SHM)** | *Unifying Bus (Miri + Loom)* | Boehm MSPC-2012 fenced 64 B atomic seqlock (`ZevrikAtomicSlot`), `Box<[UnsafeCell<AlignedBlock>]>` capability arena, TAI clock, and all-atomic NVIDIA Aerial E3 `v1.1.0` SHM ring (`3.82 µs` `.e3trace` OTA P50). |
| **`Kymara`** | `kymara-phy` | **Class A (`92.5 µs` A100 / `126.8 µs` GPU)** | [`BorrowPHY v3.0.1`](https://github.com/DuhItzAniket/BorrowPHY) | Affine typestate DMA FSM (`5/5` `compile_fail`), Vyukov bounded MPMC `LockFreeIndexRing` (Miri verified), panic-free O-RAN Split 7.2x `eCPRI BFP9`, CUDA-Graph + TensorRT 11.5 FP16 Neural RX, exact Gray-$M$-QAM $\Psi_M^{-1}$ RBIR LUT, layered 5G QC-LDPC + 16-proc HARQ-IR. |
| **`Kovara`** | `kovara-sdf` | **Class C (`0.35 µs` iso / `0.88 µs` tap)** | [`GlintSDF v1.0.0`](https://github.com/DuhItzAniket/GlintSDF) | `#![forbid(unsafe_code)]` wait-free comm/ISAC splitter (`25×` storm isolation), RF `NaN`/`±Inf` sanitizer, reciprocal OFDM pilot IFFT, $O(1)$ SAT 2D CA-CFAR + `60 KiB` Micro-Doppler CNN, Rel-19 monostatic+3-bistatic 3D FIM-EKF (`4.0 ms` CPI), and ITU-R P.526-15 3D box Fresnel TTA predictor. |
| **`Apsidal`** | `apsidal-sdk`, `apsidal-du` | **Class B (`1.45 µs` P50 / `1.50 µs` P99)** | [`Ferricage v2.0.0`](https://github.com/DuhItzAniket/Ferricage) | Zero-CVE **`Wasmtime 51.0.2`** Cranelift AOT sandbox (`max_wasm_stack(64 KiB)`), `wasm32::v128` SIMD128 + integer Q10 TS 38.214 TBS grants, `checked_add` GPU capability guard (`WASI_NN_ERR_BOUNDS = -1`), and `< 400 ns` zero-alloc hot-spare swap across 5 rogue attack vectors. |
| **`Oktara`** | `oktara-upf` | **Class D (`25.8 µs` active / `0.78 ms` P99)** | [`PithRoute v2.0.1`](https://github.com/DuhItzAniket/PithRoute) | `#![forbid(unsafe_code)]` dual-plane **N3 (`3GPP GTP-U/QFI + PFCP` + INT8 Lagrangian R-D + optional RLC-UM tolerant decode)** & **N6 (`mTLS 1.3 WebPkiClientVerifier QUIC RFC 9221` + 0-RTT XOR erasure parity + BatchNorm mean-shift)** Semantic UPF. |
| **`Collima`** | `collima-twin`, `python/collima_rt` | **Async DTIL (`0 / 802,048` RCU drops)** | *2026 DTIL Twin Forge* | `#![forbid(unsafe_code)]` ITU-R P.2040-3 28 GHz Fresnel & NVIDIA Sionna `2.2.1` (`RCSSolver`) damped Gauss-Newton EM + post-HARQ-IR calibrator (`0.8207 → 0.0067 dB`) and single cross-layer atomic RCU coordinator (`123 ns` bank swap). |

---

## 2. Google Drive Storage Hierarchy (`TESSERON/`)

| Path in Google Drive | Drive Folder / File ID | Purpose |
| :--- | :--- | :--- |
| **`TESSERON/`** *(Root)* | `1KNJJpd4C9avI6u32XMaK5fKo4Fe8beDX` | Primary persistent storage lake + turnkey `tesseron_colab_l4_a100_hil.ipynb` |
| **`TESSERON/docs/`** | `1O0_C6HfWlajtAIVCpmjQTgBclCzCVaJv` | Architecture blueprints, security audit, NVIDIA DevTools proof ledger, and roster index |
| **`TESSERON/build_cache/`** | `1jCvzIMMP9kAaXpRtE4loCCQLQizGw80a` | `sccache`, precompiled `.cwasm` guests, and Python wheels for `< 15 s` Colab rebuilds |
| **`TESSERON/scenes_and_ota/`** | `1644PDdBqj6ZFyNYotFjnewrovtje1e8_` | 3D Sionna RT 2.2.1 Munich dynamic truck/UAV XML scenes & Aerial Sense OTA caches |
| **`TESSERON/datasets/`** | `1QY9J0YMnbj0xqqAZoMlMXtl6NrGrHfwu` | Co-registered 4-cell dynamic Fresnel blockage `.e3trace` / `.tesseron.bin` replay traces |
| **`TESSERON/engines/`** | `18SNtMo1CDBKmVyqAyHp0iNE652DrEUdQ` | SM-tagged serialized TensorRT 11.5 FP16 engines (`*.sm80.engine`, `*.sm89.engine`) |
| **`TESSERON/benchmarks/`** | `1Vl42f32RxfqeXtAX6cmtkMYKsRLjvlsl` | Official `N = 50` Monte Carlo CSVs (`95%` Bootstrap CIs), velocity/multi-UE sweeps, `.nsys-rep`, and vector `.svg` figures |
| **`TESSERON/paper/`** | `1tXyPKIoDT1EQYW4C0iXD9iCTmlyoq285` | Private unified 5-repository Overleaf manuscript (`main.tex`, `references.bib`, 300-DPI PNGs, `tesseron_overleaf_project.zip`) |
