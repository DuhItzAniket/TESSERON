<p align="center">
  <img src="assets/tesseron_banner.svg" alt="TESSERON: when is a neural channel estimator worth it? A paired benchmark, study in progress" width="100%"/>
</p>

> **Status: study in progress.** There are no results to cite yet. Numbers will appear here only with the log, command and commit behind them.

## The question

When your phone sends data, the signal bounces off buildings and shifts as you move. The base station receives a distorted mix. Before it can read the data, it must work out how the signal was distorted. That step is **channel estimation**.

Engineers have done this with classical maths for decades. NVIDIA now also offers a **neural network** for the job, called ML ChEst, in Aerial, its software for running 5G and 6G base stations on GPUs.

We ask: **when does the neural estimator get more data through than a well-chosen classical one, when does it not, and can a simple rule tell in time?**

## Why it matters

- A neural network can do well on conditions like its training data and badly elsewhere.
- [NVIDIA's documentation](https://docs.nvidia.com/aerial/cuda-accelerated-ran/latest/cubb/cuphy_developer_guide/ml_chest_design.html) says its fallback to the classical method does not notice when radio conditions leave the training range, and advises checking accuracy for each deployment.
- A gain over a weak classical method may vanish against a strong one. So we compare with several.

We found no independent evaluation of this estimator. If you know of one, please open an issue.

## How it works

<p align="center">
  <img src="assets/tesseron_architecture.svg" alt="One channel draw feeds five estimators, one receiver decodes them all, and paired statistics give a verdict" width="100%"/>
</p>

Everything runs in simulation, in the link-level simulator that ships with NVIDIA Aerial. Each method receives exactly the same signal, so any difference comes from the estimator.

| Method | What it is |
|---|---|
| **ML ChEst** | NVIDIA's released neural estimator, in its PyTorch form |
| **MMSE** | Aerial's standard classical method |
| **RKHS** | A classical method that Aerial's cuPHY library also offers |
| **DFT** | A classical method in NVIDIA's simulator, not in the cuPHY estimator list we read |
| **True channel** | The simulator reveals the real distortion. Not possible in practice; it shows the receiver's own limit |

cuPHY is the part of Aerial that runs on the GPU. [Its list for the uplink](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/main/cuPHY/src/cuphy/cuphy_api.h) (`chEstAlgo`, read at commit `1e1dc27`) names two MMSE versions, RKHS and plain least squares. So if only DFT matches the neural estimator, that shows what classical maths can do, not what an Aerial user can switch on today.

At every test point the answer is *help*, *tie*, *harm* or *inconclusive*. Too little data is never called a tie. The rules are in [`bench/README.md`](bench/README.md).

## What we know, and what we do not

| Known so far | Not known yet |
|---|---|
| NVIDIA's estimator runs on a laptop GPU (RTX 4050) under WSL2 | Where it helps, ties or harms |
| All methods see identical received signals, checked bit for bit | Whether a strong classical method closes the gap |
| One of NVIDIA's reference checks failed on this GPU. We have not settled why; the software versions and GPU differ from NVIDIA's | Whether a simple rule can choose the method in time |
| The statistics give the expected error rate on synthetic data | Whether the PyTorch model matches the version inside Aerial |

**This study will not show** how the estimator behaves with real radios, or how fast it runs on a base station. It does not test the native version inside Aerial.

## Run it

### Check the statistics (any computer, about a minute)

You need Python 3.11 or newer.

```bash
git clone https://github.com/DuhItzAniket/TESSERON.git
cd TESSERON
pip install -e ".[test]"
pytest
```

### Run the simulator (NVIDIA GPU, Linux or WSL2)

1. Get [NVIDIA's Aerial source](https://github.com/NVIDIA/aerial-cuda-accelerated-ran) and set up the simulator in `simulators/lls`, following its instructions.
2. Run one small test from the TESSERON folder. Change the two paths to yours:

```bash
python -m bench.run --lls-dir ~/acar/simulators/lls --python ~/venv/bin/python \
  --phase exploration --out results/first.json -- \
  --case 7914 --mcs 19 --prb 100 --offsets=7 --arms mmse,dft,ml,genie \
  --seeds 30 --slots 4 --seed0 2000
```

3. Read the verdicts:

```bash
python -m bench.analysis results/first.json --baselines mmse,dft \
  --margin 0.02 --genie-max-bler 0.1
```

A run this small will usually say *inconclusive*. That is the correct answer for so little data.

## What is in this repository

| Folder | Contents |
|---|---|
| [`bench/`](bench/) | The benchmark: simulator harness, run wrapper, result format, statistics, tests |
| [`crates/`](crates/) | Rust building blocks from earlier work. The benchmark does not use them |
| [`legacy/`](legacy/) | Earlier simulator and published figures, kept for the record. Do not cite |

<details>
<summary>The Rust crates</summary>

| Crate | What it does |
|---|---|
| `zevrik-fabric` | Shared memory for passing radio state between threads without locks |
| `zevrik-e3` | A shared-memory ring for radio data, inspired by O-RAN E3. Not tested with NVIDIA's software |
| `kymara-phy` | Buffer handling that lets the compiler catch misuse, plus untested CUDA and TensorRT code |
| `kovara-sdf` | Radar-style processing: detection, positioning, blockage geometry |
| `apsidal-sdk`, `apsidal-du` | A WebAssembly sandbox that stops misbehaving plug-ins |
| `oktara-upf` | Splits tensors into QUIC packets and rebuilds them after loss |
| `collima-twin` | Swaps models while they are in use; fits material properties to a formula |

Test them with `cargo test --workspace --release` on Linux, after `rustup target add wasm32-unknown-unknown`.

</details>

## Corrections

Earlier published figures for latency, error rates and accuracy were not supported by the code. They are withdrawn. [`CORRECTIONS.md`](CORRECTIONS.md) lists each claim, what is true, and the evidence.

## About

An independent research project by [Aniket](https://github.com/DuhItzAniket). It uses NVIDIA Aerial but is not affiliated with or endorsed by NVIDIA. Licensed under [Apache-2.0](LICENSE).
