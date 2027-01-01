# Corrections

Earlier published figures for this project, on the `main` branch and in its releases, are not supported by its own code and logs. This file lists each one, what is true, and how we know. Nothing was erased: the old material is in [`legacy/`](legacy/) and in the git history.

Paths and line numbers refer to commit `66a8c5b`, where the earlier figures were last published. To open one: `git show 66a8c5b:<path>`.

## Withdrawn results

| Earlier claim | What is true | Evidence |
|---|---|---|
| The full loop runs in 162.67 µs P50 and meets the 250 µs slot 99.58% of the time | The GPU part was typed in, not measured. Only the CPU part was timed, and it left out the sensing step | `crates/tesseron-bench/src/munich_hil.rs:78-83` holds 104.2, 126.8 and 129.4 µs. No log for them was found |
| The GPU receiver takes 126.80 µs | The only 132-RB GPU measurement in the repository is 272.84 µs P50 and 328.21 µs P99 on an A100, above the 250 µs slot | `docs/evidence/colab_a100_live/colab_live_trtexec_nsys.txt:5` |
| A captured CUDA graph takes 16.89 µs | That is the time to *launch* the work. The script waited on a different stream from the one doing the work | The benchmark cell at commit `a1a859b`: `g.replay()` followed by `stream.synchronize()` |
| The neural receiver reaches 1.18% block errors in blockage | No neural network was involved. A function interpolated the true channel with a little noise added | `crates/kymara-phy/src/ldpc_3gpp.rs:783-839` |
| (not disclosed) | In the same simulation, about 65% of blocks failed in clear line of sight at 25 dB. The README reported errors only inside the blockage window | Re-run with 5 seeds, 2027-01-01; also visible in `samples/sample_munich_timeseries.csv` |
| ResNet-18 84.13% and ViT-Tiny 85.29% accuracy | No ResNet, ViT or dataset was used. Random class patterns were scored by a filter built from the same patterns | `munich_hil.rs:308-418` |
| The results are "surrogate-free" and "hardware-in-the-loop" | They come from a CPU simulation with hand-set constants | The rows above |

## Withdrawn ablation

The table showed that removing any engine made things worse. For most engines that outcome was built in.

| Variant | What is true | Evidence |
|---|---|---|
| Without Kymara | It called a much weaker estimator. With the same estimator in both, the difference vanished | `ldpc_3gpp.rs:783-794`; re-run: 1.08% against 1.08% |
| Without Collima | One true/false flag widened the estimator's smoothing from 1 to 14 subcarriers. The wrong beam alone had no effect | `munich_hil.rs:642`, `ldpc_3gpp.rs:799`; re-run: 1.7% with only the beam wrong, 44.7% with only the flag off |
| Without Oktara | Each failed slot added a typed-in 2 ms delay, which the pruned traffic did not pay | `munich_hil.rs:1282` |
| Without Apsidal | The socket delay was real but used a thread in the same process. The total failure came from adding the typed-in GPU time | `munich_hil.rs:433-500` |
| Without Kovara | Partly independent: about 7% against 1% block errors survives when both use one estimator. The baseline recovery timer was still hand-set | `munich_hil.rs:1110`; re-run |

## Withdrawn evidence

| Item | What is true |
|---|---|
| `tesseron_formal_verification_proof.png` | Not a capture of this code. It names three Loom tests that exist in no commit. The underlying statement, that three Loom tests pass, is correct |
| `tesseron_50seed_benchmark_proof.png` | Re-typed output. It contains text the program never prints |
| `sample_collima_dtil_calibration.json` | Not the output of any program here. Its fields and values match neither generator |
| `dtil_sionna22_forge.py --mode sionna-rt-gpu` | Did no ray tracing. It ran the same formula as the CPU mode and recorded the GPU name |
| `generate_sionna22_isac.py` | Generated no scene and trained nothing. It wrote hand-set weights |
| `export_kymara_bank.py` | Exported networks with random, untrained weights |
| Aerial E3 "over-the-air replay" | The trace was made by the same program moments earlier |
| Colab notebook | Its last cell writes a script with an indentation error, so it cannot reproduce its own log |

## Corrected wording

| Earlier wording | Accurate statement |
|---|---|
| Exact 3GPP LDPC and TDL channels | A working layered decoder on a small custom code (20 x 30 base matrix, no CRC), and an invented six-tap channel |
| NVIDIA Aerial E3 `SharedMemoryHeader v1.1.0` | Our own shared-memory layout. It was never tested against NVIDIA's software |
| Trained DopplerNetV2, calibrated reflex network | Hand-written weights |
| EKF tracker, 60 KiB micro-Doppler CNN in `kovara-sdf` | An alpha-beta tracker, and no CNN in this repository |
| 3GPP GTP-U/PFCP user-plane function | A GTP-U header parser and a rule table. No PFCP session protocol |
| The twin calibration recovers the materials (0.8207 to 0.0067 dB) | The reflection fit improves on noiseless data from the same formula. Conductivity is not recovered: 0.17 against a true 1.42 S/m for concrete |
| 0 allocations during 200 sandbox faults | Normal ticks allocate nothing. Handling the 200 faults made 320 small allocations |
| 0 of 802,048 slots dropped during model swaps | 802,048 is a loop count that changes with each run. There was no deadline to miss. The test shows that a reader never saw a half-finished swap |
| 0 CVEs, formally verified | The RustSec check found nothing on 2026-12-18. Loom and Miri tests pass for specific tests. Neither is a proof about the whole system |
| The four companion repositories' numbers | Not repeated here. See each repository's own corrections |

## What held up

Checked in CI at `66a8c5b` and partly re-run on 2027-01-01:

- The shared-memory seqlock and arena pass their Loom and Miri tests.
- The compiler rejects all five deliberate misuses of a DMA buffer.
- The Wasm sandbox contained 200 of 200 injected faults of five kinds.
- QUIC tiling rebuilt 100 of 100 frames with about 14% of datagrams dropped, on loopback.
