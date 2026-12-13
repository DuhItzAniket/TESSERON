# PithRoute — Technical Documentation & Integration Dossier

**Source Repository:** [`DuhItzAniket/PithRoute`](https://github.com/DuhItzAniket/PithRoute) (Release `v1.0.0`, CI green)  
**Domain:** L3 / 6G Semantic User Plane Function (UPF), Channel-Adaptive Latent Tensor Pruning, Edge Split-AI Routing  
**Core Stack:** Rust (2021, `tokio`, `quinn`, `zerocopy`, `dashmap`, `memmap2`, `pyo3`/`maturin`) + Python (**NVIDIA Sionna 2.x** + PyTorch)

---

## Executive Summary

**PithRoute** is a memory-safe, zero-copy Rust 6G User Plane Function (**`GistUPF`**) paired with a sub-20 µs channel-adaptive semantic pruning engine (**`PareUPF`**) driven by real-time wireless CSI/SNR from **NVIDIA Sionna 2.x** (or a companion L1 PHY receiver such as `BorrowPHY`).

When edge devices offload intermediate neural feature tensors (e.g., `[1, 256, 8, 8]` FP16/FP32) across fading 6G links, classical bit-exact IP+ARQ suffers multi-millisecond retransmission stalls during deep fades while static compression imposes a permanent accuracy tax at high SNR. PithRoute dynamically scores and prunes low-importance latent channels on the wire in **9.03–17.12 µs**, packs compact bitmasks + sparse tensors, and reconstructs zero-filled tensors at the egress edge in **1.40 µs**.

---

## Documentation Map (In This Folder)

| File | Contents |
| :--- | :--- |
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | Crate architecture, zero-copy/lock-free invariants, data-flow lifecycle, and mathematical rate-distortion & Taylor sensitivity formulation. |
| [`INTERFACES_AND_PROTOCOLS.md`](INTERFACES_AND_PROTOCOLS.md) | Exact binary wire layouts (`SemanticPduHeader` 48B, `TelemetryRecord` 28B, **`ShmCsiSlot` 32B**), Rust traits (`PruningPolicy`, `ChannelOracle`), QUIC RFC 9221 API, Python `pare_py` & `sionna_bridge` APIs, and CLI flags. |
| [`BENCHMARKS_AND_RESULTS.md`](BENCHMARKS_AND_RESULTS.md) | Verified Criterion microbenchmarks, 1/10/100-session `hdrhistogram` scaling, and full **NVIDIA A100 Split ResNet-18 (CIFAR-10) + Live Sionna 2.x + 5G NR LDPC** 5-policy ablation results. |
| [`INTEGRATION_GUIDE.md`](INTEGRATION_GUIDE.md) | Cross-repo wireframing blueprint for combining **PithRoute** with **`BorrowPHY`**, **`GlintSDF`**, and **`Ferricage`** inside **TESSERON**, plus Colab+ A100 & Sionna 2.x engineering lessons learned. |
| [`figures/`](figures/) | 4 vector SVG charts generated directly from the A100 + Colab+ runs (`fig1`–`fig4`). |
| [`data/`](data/) | Raw verified CSV logs (`resnet18_sionna_ablation.csv`, `gist_upf_stress.csv`). |

---

## High-Level System Architecture

```mermaid
flowchart LR
    UE["Edge UE<br/>Split ResNet-18 Encoder<br/>[1, 256, 8, 8] FP16"] -->|"Semantic PDU<br/>(UDP / QUIC RFC 9221)"| GIST

    subgraph UPF["PithRoute 6G User Plane (Rust, Zero-Copy)"]
        GIST["GistUPF<br/>Lock-Free DashMap<br/>UDP + QUIC RFC 9221"]
        PARE["PareUPF / pare-py<br/>PruningPolicy Engine<br/>(Magnitude / SNR / Taylor)"]
        GIST <-->|"TensorView + ChannelContext"| PARE
    end

    subgraph PHY["Wireless CSI & L1 Telemetry"]
        L1["NVIDIA Sionna 2.x (3GPP TDL-C + 5G LDPC)<br/>or Companion L1 Receiver (BorrowPHY)"]
        ORACLE["ChannelOracle<br/>ShmChannelOracle (32B mmap)<br/>or PyO3SionnaOracle"]
        L1 -->|"Live SNR / TBS<br/>(<50 ns Zero-GIL SHM)"| ORACLE
    end

    ORACLE -->|"Instantaneous CSI"| GIST
    GIST -->|"Pruned Sparse Tensor<br/>+ 32B Channel Bitmask"| CH(("6G Wireless<br/>Fading Link"))
    CH --> EGRESS["Egress Edge<br/>Zero-Fill Reconstructor<br/>(1.40 µs)"]
    EGRESS --> DEC["Split AI Decoder<br/>Top-1 Inference"]
```

---

## External Artifacts & Cloud Storage Links

- **GitHub Source (`v1.0.0`):** `https://github.com/DuhItzAniket/PithRoute`
- **Google Drive Storage Root (`6G_Research_Artifacts/`):** `https://drive.google.com/drive/folders/1q8ymEcpIyUAVh3TAJGG5UtYHau0AvAuZ`
  - Trained Split ResNet-18 CIFAR-10 checkpoint (`42.7 MB`): `MyDrive/6G_Research_Artifacts/PithRoute/checkpoints/split_resnet18_cifar10.pt` (Drive ID: `1p41yuUzaj4nD-sziP0B5ygXgs5mKKT7S`)
  - A100 Sionna 5G LDPC Ablation CSV: `MyDrive/6G_Research_Artifacts/PithRoute/traces/resnet18_sionna_ablation.csv` (Drive ID: `1lh7Ty_PqJbC9cOWQ4ftCs67oCpa-BM0e`)
  - Multi-Session Stress CSV: `MyDrive/6G_Research_Artifacts/PithRoute/traces/gist_upf_stress.csv` (Drive ID: `1AwL49f3PCHogy9p0GtWJy7qpHlwiQk_a`)
- **Google Colab+ GPU Notebooks:**
  - `01_pithroute_sionna_eval.ipynb` (Sionna bridge + Rust `pith-eval` + `PyO3`): `https://colab.research.google.com/drive/1Ua5bkhKByKk3DpkuwbJKhR1saPa0EVie`
  - `02_split_resnet18_sionna_eval.ipynb` (Split ResNet-18 + `pare_py` + live Sionna 5G LDPC A100 sweep): `https://colab.research.google.com/drive/1G9FM8x5jqeCgG4w257YxO5i6S4kdKH1Y`
