# PithRoute — Binary Wire Protocols, Shared-Memory IPC & API Contracts

Use this specification when wireframing or integrating **PithRoute** with **`BorrowPHY`**, **`GlintSDF`**, **`Ferricage`**, or any external 6G PHY/Edge component inside **TESSERON**.

---

## 1. Wire Protocol: `SemanticPduHeader` (48 Bytes, Network Byte Order / Big-Endian)

Defined in `crates/pith-protocol/src/header.rs`. Derives `zerocopy::{FromBytes, IntoBytes, Immutable, KnownLayout, Unaligned}`.

```text
Offset  Size  Field               Type    Notes
------  ----  ------------------  ------  ---------------------------------------------------
0       4     magic               [u8;4]  b"PITH"
4       1     version             u8      1
5       1     flags               u8      bit0=FLAG_PRUNED, bit1=FLAG_HAS_BITMASK, bit2=FLAG_TELEMETRY
6       1     dtype               u8      0=F32, 1=F16, 2=BF16, 3=I8
7       1     pruning_mode        u8      0=none, 1=magnitude, 2=snr-adaptive, 3=sensitivity
8       8     session_id          u64 BE  Unique 6G Semantic PDU Session ID
16      4     seq_num             u32 BE  Monotonic per-session sequence number
20      4     task_id             u32 BE  Downstream AI task / split-layer ID
24      8     tensor_shape        [u16;4] Original unpruned NCHW shape [N, C, H, W] (each BE)
32      4     deadline_us         u32 BE  End-to-end latency deadline budget (µs)
36      2     pruning_ratio_bps   u16 BE  Applied pruning ratio in basis points (0..=10000)
38      2     snr_centidb         i16 BE  Observed channel SNR in 0.01 dB increments
40      2     mask_len            u16 BE  Trailing importance_mask length in bytes (ceil(C/8))
42      2     reserved            u16 BE  Reserved for 5QI / network slice ID
44      4     payload_len         u32 BE  Trailing sparse tensor payload length in bytes
------  ----  ------------------  ------  ---------------------------------------------------
Total fixed header: 48 bytes
Followed immediately by:
  - importance_mask: [u8; mask_len]  (LSB-first: bit (c & 7) of byte (c >> 3) == 1 => channel c retained)
  - sparse_payload:  [u8; payload_len] (contiguous NCHW slices of retained channels in ascending index order)
```

---

## 2. Telemetry Record: `TelemetryRecord` (28 Bytes, Network Byte Order)

Defined in `crates/pith-protocol/src/telemetry.rs`. Packed `#[repr(C)]` with network-endian `zerocopy` wrappers (`8+4+4+4+4+2+2 = 28` bytes).

| Offset | Size | Field | Type |
| :---: | :---: | :--- | :--- |
| 0 | 8 | `session_id` | `u64 BE` |
| 8 | 4 | `seq_num` | `u32 BE` |
| 12 | 4 | `original_bytes` | `u32 BE` |
| 16 | 4 | `forwarded_bytes` | `u32 BE` |
| 20 | 4 | `processing_ns` | `u32 BE` |
| 24 | 2 | `snr_centidb` | `i16 BE` |
| 26 | 2 | `pruning_ratio_bps` | `u16 BE` |

---

## 3. Zero-Copy Shared-Memory CSI Contract: `ShmCsiSlot` (32 Bytes, Little-Endian)

**This is the primary cross-layer L1 ↔ L3 integration bus** between `BorrowPHY` (or NVIDIA Sionna / `GlintSDF` / `Ferricage`) and `GistUPF`.

- **Rust definition (`crates/gist-upf/src/oracle.rs`):**
  ```rust
  #[repr(C)]
  #[derive(Debug, Clone, Copy, Default, FromBytes, IntoBytes, Immutable, KnownLayout)]
  pub struct ShmCsiSlot {
      pub session_id: u64,          // offset 0  (8B)
      pub seq_num: u32,             // offset 8  (4B)
      pub snr_db: f32,              // offset 12 (4B) - instantaneous post-fading SNR (dB)
      pub fading_gain_db: f32,      // offset 16 (4B) - instantaneous fading gain relative to base SNR
      pub slot_capacity_bytes: u32, // offset 20 (4B) - 0 => auto-compute via Shannon scaling
      pub generation: u64,          // offset 24 (8B) - >0 marks slot valid/populated
  }
  // Total: 32 bytes exact
  ```
- **Python struct format (`sionna_bridge/sionna_bridge/shm_csi.py`):**
  ```python
  SLOT_STRUCT = struct.Struct("<QIffIQ")  # 32 bytes exact
  ```
- **Indexing convention:** Flat memory-mapped file of `num_slots * 32` bytes; slot index is `session_id % num_slots`.
- **Reader (`GistUPF`):** `ShmChannelOracle::open(path, fallback_snr_db)` — read-only `mmap`, zero locks, `< 50 ns` read latency.
- **Writer (L1 / Sionna):** `ShmChannelOracle::create_backing_file(path, num_slots)` + `ShmChannelOracle::write_slot(...)` in Rust, or `ShmCsiPublisher(path, num_slots).publish(...)` in Python.

---

## 4. Core Rust Trait & Crate APIs

### `pare-upf`
```rust
pub trait PruningPolicy: Send + Sync {
    fn name(&self) -> &'static str;
    fn policy_id(&self) -> u8;
    fn compute_pruning_ratio(&self, tensor: &TensorView<'_>, ctx: &ChannelContext<'_>) -> f32;
    fn select_channels(
        &self,
        tensor: &TensorView<'_>,
        ctx: &ChannelContext<'_>,
        mask_out: &mut [u8],
    ) -> PruningDecision;
}

pub fn prune_and_pack(
    policy: &dyn PruningPolicy,
    tensor: &TensorView<'_>,
    ctx: &ChannelContext<'_>,
    mask_out: &mut Vec<u8>,
    payload_out: &mut Vec<u8>,
) -> Result<PruningDecision, TensorError>;

pub fn reconstruct_tensor(
    sparse_payload: &[u8],
    shape: [usize; 4],
    dtype: WireDType,
    mask: BitmaskView<'_>,
    out: &mut Vec<u8>,
) -> Result<(), TensorError>;
```

### `gist-upf`
```rust
pub trait ChannelOracle: Send + Sync {
    fn query_link(&self, session_id: u64, seq_num: u32) -> ChannelState;
}
// Implementations: MockFadingOracle (Awgn / Rayleigh / TdlC), ShmChannelOracle, PyO3SionnaOracle (--features sionna-pyo3)

// UDP router:
GistUpf::bind(bind_addr, default_next_hop, accuracy_floor, oracle, policy).await?;
// QUIC RFC 9221 unreliable datagram router:
let (server_cfg, client_cfg) = make_self_signed_quic_configs(1400)?;
QuicGistUpf::bind(bind_addr, server_cfg, default_next_hop, accuracy_floor, oracle, policy)?;
```

---

## 5. Python APIs (`pare_py` & `sionna_bridge`)

### Native Rust Extension (`crates/pare-py`, built via `maturin`)
```python
import pare_py

mask_bytes, sparse_bytes, ratio, retained, proc_us = pare_py.pare_prune_and_pack(
    data=raw_tensor_bytes,           # little-endian NCHW bytes
    shape=[1, 256, 8, 8],
    dtype="f16",                     # "f32" | "f16" | "bf16" | "i8"
    policy="snr-adaptive",           # "magnitude" | "snr-adaptive" | "sensitivity" | "joint-pareto"
    snr_db=6.0,
    fixed_ratio=0.5,
    target_budget_bytes=16384,       # optional int
    accuracy_floor=0.85,
    sensitivity_weights=weights_256, # optional list[float]
)

dense_bytes, recon_us = pare_py.pare_reconstruct(
    sparse_payload=rx_sparse_bytes,
    mask_bytes=mask_bytes,
    shape=[1, 256, 8, 8],
    dtype="f16",
)
```

### Wireless Channel & Split-AI Bridge (`sionna_bridge`)
```python
from sionna_bridge.channel_sim import simulate_transmission, get_channel_snr
from sionna_bridge.shm_csi import ShmCsiPublisher
from sionna_bridge.split_resnet import (
    SplitResNet18,
    compute_taylor_channel_sensitivity,
    evaluate_resnet18_over_sionna,
)

rx_bytes, ber, eff_snr_db = simulate_transmission(
    payload_bytes, snr_db=6.0, channel_model="awgn", seed=42, use_ldpc=True
)
```

---

## 6. CLI Binaries

```bash
# Run GistUPF UDP semantic router daemon
cargo run --release -p gist-upf -- \
  --bind 127.0.0.1:9000 --egress 127.0.0.1:9001 \
  --snr-db 6.0 --seed 42 --policy snr-adaptive --accuracy-floor 0.85

# Run 5-policy ablation sweep + multi-session hdrhistogram stress benchmark
cargo run --release -p pith-eval -- \
  --num-pdus 500 --channel tdl-c --seed 42 \
  --output-csv pith_eval_ablation.csv --stress-csv gist_upf_stress.csv
```
