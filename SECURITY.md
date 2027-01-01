# Security

This is a research repository. Do not deploy it in a live network.

## Reporting a problem

Open a GitHub issue. If the problem could harm someone who uses the code, use GitHub's private vulnerability reporting instead, if it is enabled for this repository.

## What is checked

| Check | Covers | Where |
|---|---|---|
| RustSec advisory scan | Known vulnerabilities in the locked Rust dependencies, at the time CI runs | CI |
| Loom | Three tests of the seqlock and arena in `zevrik-fabric` | CI |
| Miri | Tests in `zevrik-fabric` and `zevrik-e3`, and one test in `kymara-phy` | CI |
| Fault injection | Endless loop, out-of-bounds write, memory exhaustion, stack overflow and a forged host call in the Wasm sandbox | `crates/apsidal-du/tests` |
| Compiler lint | Every `unsafe` block must carry a written justification | Clippy in CI |

`kovara-sdf`, `oktara-upf` and `collima-twin` contain no `unsafe` code. The others do. These checks reduce risk; they are not a proof that the system is safe.

## Known gaps

- The CUDA and TensorRT code in `kymara-phy` (`cuda-trt` feature) is not built or tested in CI.
- The shared-memory layout in `zevrik-e3` is our own. It has not been tested against NVIDIA's software.
- QUIC tests run on one machine over loopback.
- Python dependencies are not scanned.

A list of Rust dependencies is in [`docs/security/sbom.spdx.json`](docs/security/sbom.spdx.json).
