# Second GPU check: results

Run on 2027-01-01 on an NVIDIA A100 (40 GB, Google Colab), following [the plan committed beforehand](../../preregistration/second_gpu.md). All 24 blocks finished.

## Answer

*Do the results of confirmation run 1 change on a data-centre GPU?*

**Barely.** Of 36,000 decoded blocks, 8 had a different outcome. All 8 came from the neural estimator. The four other methods gave the same outcome on every block.

- **The GPU effect is small by the plan's rule.** The largest change in any block error rate was 0.0025. The limit was 0.01.
- **17 of 18 primary verdicts are unchanged. One changed:** ML ChEst against DFT at point F went from *help* to *inconclusive*.

## The verdict that changed

Point F (fast movement) against DFT was already marked borderline. One decoded block changed, moving the gain from 3.7 to 3.6 points, and that was enough to cross the line. Over 20 resampling seeds, the verdict was *help* in 19 on the laptop and in none on the A100 (adjusted p from 0.058 to 0.075). That resampling check was not in the plan.

**So we no longer count F against DFT as a shown advantage.** The measured gain is nearly the same on both GPUs. It is too close to our bar to call.

## NVIDIA's reference cases

NVIDIA ships 18 reference cases with the model. An output passes if its relative error is below 0.005.

| GPU | PyTorch | Cases over the limit | 33 PRB, CDM | 65 PRB, CDM | 273 PRB, CDM | 273 PRB, FDM |
|---|---|---:|---:|---:|---:|---:|
| A100 | 2.11, NVIDIA's locked environment | 4 of 18 | 0.103 | 0.050 | 0.287 | 0.020 |
| A100 | 2.16 | 4 of 18 | 0.103 | 0.050 | 0.287 | 0.020 |
| RTX 4050 laptop | 2.16 | 4 of 18 | 0.103 | 0.050 | 0.198 | 0.020 |

Values are relative errors with TF32 shortcuts off, the setting used in all our runs. On the A100, PyTorch's default setting gave the same four failures.

- NVIDIA's own test, unmodified and in its locked environment, also fails on the A100: `test_golden_fixture_reproduces_on_cuda`, at the 33 PRB case. It stops at the first failure.
- **The PyTorch version is not the cause**, and neither is the laptop.
- NVIDIA's reference file says it was made on an RTX PRO 4500 Blackwell. A dependence on the GPU type is the likeliest explanation left. We have not tested that GPU, so this is not proven.

## Notes on the run

- **These are not new draws.** The seeds are those of run 1, so the two runs must not be pooled.
- **One restart.** The first attempt was stopped after about half a minute, before any block finished, because parallel jobs were competing for processor threads. The restart gave each job one thread (`OMP_NUM_THREADS=1`) and ran eight at a time. No result had been seen.
- The driver and host processor also differ between the machines.
- Two GPUs are not all GPUs.

## Reproduce

[`runs/`](runs/) holds the 24 raw files, each with its command, seeds, GPU, versions and commits. No GPU is needed for the comparison:

```bash
python -m bench.compare_gpu --first "bench/results/confirmation_1/runs/*.json" \
  --second "bench/results/second_gpu/runs/*.json"
```

Its report is saved as [`comparison.json`](comparison.json). [`bench/second_gpu.sh`](../../second_gpu.sh) ran the work on the A100.
