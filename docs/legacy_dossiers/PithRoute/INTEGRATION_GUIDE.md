# TESSERON Cross-Repo Integration & Wireframing Guide (`PithRoute`)

This document is written specifically for the **TESSERON** architecture/integration session that will unify or wireframe the 4 NVIDIA 6G Rust repositories:

- **`DuhItzAniket/BorrowPHY`** — L1 / PHY memory-safe zero-copy Rust + TensorRT runtime for Sionna PUSCH neural receivers.
- **`DuhItzAniket/PithRoute`** *(this dossier)* — L3 / Semantic 6G UPF (`GistUPF`) + sub-20 µs channel-adaptive latent pruning engine (`PareUPF`).
- **`DuhItzAniket/GlintSDF`** — Companion 6G / Rust / NVIDIA component.
- **`DuhItzAniket/Ferricage`** — Companion 6G / Rust / NVIDIA component.

---

## 1. Cleanest Integration Seams Exposed by `PithRoute`

### Seam A: Zero-Copy L1 → L3 Shared-Memory CSI Bus (`ShmCsiSlot`)
- **Best for:** `BorrowPHY` (L1) → `PithRoute` (L3 `GistUPF`), or any real-time PHY/channel estimator feeding SNR/CSI.
- **How:** L1 writes a 32-byte `#[repr(C)]` [`ShmCsiSlot`](INTERFACES_AND_PROTOCOLS.md#3-zero-copy-shared-memory-csi-contract-shmcsislot-32-bytes-little-endian) into a shared `mmap` file (`/dev/shm/tesseron_csi.shm`) at 5G/6G slot cadence (250–500 µs). `GistUPF` reads it via `ShmChannelOracle` in `< 50 ns` with **zero Python GIL and zero syscalls**.
- **Benefit:** Keeps L1 GPU CUDA streams (`BorrowPHY`) and L3 network event loops (`GistUPF`) decoupled in separate OS processes or threads without lock contention.

### Seam B: Direct Cargo Workspace / Path Crate Reuse
All core `PithRoute` crates are cleanly decoupled libraries with zero circular dependencies:
- Import **`pith-protocol`** anywhere you need the 48-byte `SemanticPduHeader`, compact `BitmaskView`/`BitmaskMut`, or `TelemetryRecord`.
- Import **`pare-upf`** anywhere you need `< 20 µs` NCHW tensor channel pruning (`PruningPolicy` trait) or `1.4 µs` zero-fill reconstruction (`no` tokio or networking deps!).
- Import **`gist-upf`** for the async UDP + QUIC RFC 9221 Semantic UPF data plane and `ChannelOracle` trait.

### Seam C: Unified Transport Envelope (`SemanticPduHeader` over UDP / QUIC RFC 9221)
- Any upstream module (e.g., `GlintSDF`, `Ferricage`, or edge AI encoder) can emit raw frames starting with `b"PITH"` (48-byte fixed header + optional mask + payload) over UDP or QUIC RFC 9221 datagrams.
- `task_id: u32` and `reserved: u16` (5QI / slice ID) in `SemanticPduHeader` are ready to multiplex multiple AI tasks or security/isolation domains across a shared `TESSERON` fabric.

### Seam D: Native Python/PyTorch Wheel (`crates/pare-py`)
- Any Python/Sionna/PyTorch workload across TESSERON can call native Rust `PareUPF` directly (`pare_py.pare_prune_and_pack` / `pare_py.pare_reconstruct`) without FFI boilerplate.

---

## 2. Production Engineering Gotchas Already Solved (Save Time in TESSERON!)

When running Rust + `PyO3`/`maturin` + **NVIDIA Sionna** on **Google Colab+ (T4/A100)**:

1. **NVIDIA Sionna 2.x Uses PyTorch (`sionna.phy`), NOT TensorFlow:**
   - Passing `tf.Tensor` into `sionna.phy` blocks raises `RuntimeError: tf.Tensor does not support DLPack export with a non-None stream`.
   - Always pass native `torch.Tensor` (on `cuda` or `cpu`) into `sionna.phy.mapping`, `sionna.phy.channel`, and `sionna.phy.fec.ldpc`.
2. **Cache Sionna 5G NR LDPC Encoders/Decoders (`@lru_cache` + Fixed Codeblock Size):**
   - Instantiating `LDPC5GEncoder(k, n)` / `LDPC5GDecoder` per packet rebuilds parity-check matrices every time (~50× slower).
   - Use a fixed codeblock size (`k_cb = 1024, n_cb = 2048`), cache the blocks via `@lru_cache`, pad/unpad payloads, and wrap calls in `with torch.no_grad():`.
3. **Avoid Double-Fading:**
   - If you already compute post-fading instantaneous SNR (`inst_snr` from 3GPP TDL-C/CDL-C), pass `channel_model="awgn"` into `simulate_transmission(..., snr_db=inst_snr)` so Rayleigh fading isn't applied twice.
4. **`maturin` on Colab+ System Python:**
   - Colab has no virtualenv, so `maturin develop` fails. Always use:
     ```bash
     maturin build --release -i $(which python3) && pip install --force-reinstall target/wheels/*.whl
     ```
     followed by `importlib.invalidate_caches()` before importing in the same notebook cell.
5. **Rust Workspace & Nested `target/` Hygiene:**
   - Keep `PyO3` `cdylib` extension crates (`crates/pare-py`) in `workspace.exclude` so `cargo test --workspace` and `cargo clippy --workspace --all-targets -- -D warnings` stay green in CI without requiring `libpython` linking.
   - Use `target/` (unanchored) in `.gitignore` so excluded crate `target/` directories are never committed.

---

## 3. Suggested TESSERON Unified Layer Stack (Starting Point for Next Session)

```text
+-------------------------------------------------------------------------+
| Application / Split-AI Edge Inference (PyTorch / TensorRT / Colab+ GPU) |
+-------------------------------------------------------------------------+
| L3 Semantic UPF & Pruning   : PithRoute (GistUPF + PareUPF + QUIC 9221) |
+-------------------------------------------------------------------------+
| Cross-Layer Zero-Copy Bus   : ShmCsiSlot (32B mmap) / Zero-Copy Rings   |
+-------------------------------------------------------------------------+
| L1 AI-RAN PHY Runtime       : BorrowPHY (Typestate CUDA + TensorRT FFI) |
+-------------------------------------------------------------------------+
| Companion Modules           : GlintSDF & Ferricage (TBD in TESSERON)    |
+-------------------------------------------------------------------------+
```
