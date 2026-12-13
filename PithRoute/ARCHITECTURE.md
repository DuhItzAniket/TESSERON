# PithRoute — System Architecture & Design Invariants

## 1. Cargo Workspace & Python Package Layout

```text
PithRoute/
├── crates/
│   ├── pith-protocol/   # Zero-copy wire structs (SemanticPduHeader 48B, TelemetryRecord 28B, BitmaskView/Mut)
│   ├── pare-upf/        # PruningPolicy trait, Magnitude/SnrAdaptive/Sensitivity pruners, FP16 LUT, Criterion benches
│   ├── pare-py/         # Standalone maturin/PyO3 cdylib exposing Rust PareUPF directly to PyTorch (excluded from default cargo test)
│   ├── gist-upf/        # Lock-free async Semantic UPF (UDP + QUIC RFC 9221, DashMap lazy sessions, Mock/SHM/PyO3 Oracles)
│   └── pith-eval/       # 5-policy ablation harness & hdrhistogram multi-session tail-latency stress suite
├── sionna_bridge/
│   └── sionna_bridge/
│       ├── channel_sim.py   # PyTorch-backed NVIDIA Sionna 2.x (sionna.phy) + cached 5G NR LDPC (1024/2048) + fallback
│       ├── shm_csi.py       # Zero-copy mmap CSI publisher matching Rust ShmCsiSlot (32B)
│       ├── split_resnet.py  # Split ResNet-18 (CIFAR-10) at [B, 256, 8, 8] + first-order Taylor sensitivity + evaluation loop
│       └── split_task.py    # Lightweight CPU CI synthetic vibration/cosine-accuracy scaffold
├── scripts/
│   └── generate_ieee_figures.py  # Zero-dependency vector SVG generator for IEEE charts
└── notebooks/
    ├── 01_pithroute_sionna_eval.ipynb
    └── 02_split_resnet18_sionna_eval.ipynb
```

---

## 2. Strict Systems & Research Invariants

1. **Zero-Copy Ingress Framing (`pith-protocol` + `gist-upf`):**
   - Incoming UDP and QUIC datagrams are frozen into `bytes::Bytes`.
   - `SemanticPduView::parse(&[u8])` casts the leading 48 bytes via `zerocopy::FromBytes::ref_from_prefix` (`Unaligned`, network byte order) and slices `importance_mask` and `payload` as borrowed `&[u8]` views — **zero heap allocations and zero payload copies** on ingress.
2. **Lock-Free Lazy Session Plane (`gist-upf/src/session.rs`):**
   - Legacy 5G/6G UPFs require 10–50 ms PFCP control-plane session setup before forwarding user-plane traffic.
   - `GistUPF` uses a sharded `DashMap<u64, Arc<SessionState>>` with `get_or_lazy_create(session_id)` and relaxed `AtomicU64` counters (`pdus_forwarded`, `bytes_in`, `bytes_out`, `total_processing_ns`), eliminating mutex contention and setup stalls across 100+ concurrent sessions.
3. **Zero-Allocation Hot Pruning Path (`pare-upf`):**
   - For channel counts $C \le 1024$ (all standard edge CNN/ViT split points), channel energy scoring and `select_nth_unstable_by` top-$k$ selection execute entirely on the stack (`[f32; 1024]` and `[(f32, u16); 1024]`).
   - FP16 L2 energy uses a precomputed 32,768-entry L2-resident lookup table (`OnceLock<Box<[f32; 32768]>>`, 128 KiB, sign bit masked via `bits & 0x7FFF`) with 4-way unrolled `slice::as_chunks` loops.
   - FP32 L2 energy uses 4-way unrolled `as_chunks::<16>()` auto-vectorizing cleanly to AVX2/FMA (**9.03 µs** for 64 KiB = **6.76 GiB/s**).
   - Egress `reconstruct_tensor` uses hardware `POPCNT` (`count_ones()`) and `trailing_zeros()` bit-scanning to scatter retained channels into a zero-filled dense buffer in **1.40 µs** (**21.80 GiB/s**).
4. **Zero-GIL Cross-Process CSI Ingestion (`ShmChannelOracle`):**
   - Calling Python via `PyO3` per packet acquires the GIL. For line-rate UPF operation, `ShmChannelOracle` memory-maps (`memmap2::Mmap`) a flat array of 32-byte `ShmCsiSlot` records written by NVIDIA Sionna or an L1 Rust receiver (`BorrowPHY`). `GistUPF` reads instantaneous SNR and slot capacity in `< 50 ns` with zero syscalls and zero GIL locks.
5. **Reproducible Cross-Language Fading Seeds:**
   - Both Rust (`MockFadingOracle` using `ChaCha8Rng`) and Python (`sionna_bridge.channel_sim._mix_seed`) share the exact 64-bit SplitMix/Knuth key-mixing constants (`0x9E3779B97F4A7C15`, `0xBF58476D1CE4E5B9`, `0x94D049BB133111EB`) keyed on `(seed, session_id, seq_num)`, ensuring all comparison baselines observe identical fading realizations.

---

## 3. Rate-Distortion & Channel-Adaptive Pruning Model (`PareUPF`)

Given latent tensor $\mathbf{Z} \in \mathbb{R}^{N \times C \times H \times W}$ and instantaneous post-fading link SNR $\gamma_t$ (in dB):

1. **Logistic SNR-to-Pruning Mapping:**
   $$p_{\text{snr}}(\gamma_t) = p_{\min} + \frac{p_{\max} - p_{\min}}{1 + \exp\bigl(\kappa (\gamma_t - \gamma_{\text{mid}})\bigr)}$$
   Defaults: $\gamma_{\text{low}} = -2\text{ dB}$, $\gamma_{\text{high}} = 18\text{ dB}$ ($\gamma_{\text{mid}} = 8\text{ dB}$), $p_{\min} = 0.05$, $p_{\max} = 0.85$, $\kappa = 0.30$.

2. **Accuracy-Floor & Shannon Transport-Block Constraints:**
   - Accuracy floor cap: $p_{\text{cap}} = \text{clamp}(1 - 0.5 A_{\min}^2,\; 0,\; 0.95)$
   - Instantaneous Shannon slot capacity (reference 32 KiB at 10 dB):
     $$B_t = \max\!\left(256,\; B_{\text{ref}} \cdot \frac{\log_2(1 + 10^{\gamma_t / 10})}{\log_2(1 + 10)}\right)$$
   - Final pruning ratio:
     $$p_t = \text{clamp}\!\left(\max\!\left(\min(p_{\text{snr}}(\gamma_t),\, p_{\text{cap}}),\; 1 - \frac{B_t}{|\mathbf{Z}|}\right),\; 0,\; 0.98\right)$$

3. **Modular Channel Ranking Policies (`PruningPolicy` trait):**
   - **`MagnitudePruner` (ID `1`):** Fixed pruning ratio, ranked by per-channel L2 energy $\|\mathbf{Z}_c\|_2^2$.
   - **`SnrAdaptivePruner` (ID `2`):** Adaptive $p_t$, ranked by $\|\mathbf{Z}_c\|_2^2$ (or $w_c \cdot \|\mathbf{Z}_c\|_2^2$ in `Joint Pareto` mode when task sensitivity weights $w_c$ are provided).
   - **`SensitivityPruner` (ID `3`):** Adaptive $p_t$, ranked directly by first-order Taylor expansion importance:
     $$w_c = \mathbb{E}\!\left[\left|\sum_{h,w} z_{c,h,w} \frac{\partial \mathcal{L}}{\partial z_{c,h,w}}\right|\right]$$
     Bypasses per-packet L2 scanning altogether (~3× faster at high SNR).

---

## 4. Transport Modes (`GistUPF`)

| Mode | Implementation | Properties |
| :--- | :--- | :--- |
| **UDP Raw Semantic PDU** | `gist_upf::GistUpf` (`tokio::net::UdpSocket`) | Minimal overhead, supports up to 65,507 B datagrams (full `[1, 256, 8, 8]` FP16 32 KiB tensor in a single packet). |
| **QUIC RFC 9221 Unreliable Datagrams** | `gist_upf::QuicGistUpf` (`quinn` + `rustls` + `rcgen`) | TLS 1.3 encrypted & authenticated 6G Semantic PDU sessions with **zero head-of-line (HoL) blocking** and configurable `initial_mtu` / `min_mtu`. |
