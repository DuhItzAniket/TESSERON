# Confirmation run 1: results

> **Later check:** [the same run on an A100](../second_gpu/) changed one verdict. F against DFT, marked borderline below, became inconclusive there, so we no longer count it as a shown advantage. This page keeps the original laptop results.

Run on 2027-01-01, following [the plan committed beforehand](../../preregistration/confirmation_1.md). All 24 blocks finished on the first attempt. Nothing was rerun, dropped or added.

<img src="../../../assets/confirmation_1.svg" alt="Block error rate of each estimator at six test points. The table below has the same numbers." width="100%"/>

## Answer to the question

*How much of the neural estimator's gain over MMSE remains against RKHS and DFT?*

- **Wide signals with long echoes (B, C, D): little remains against DFT.** DFT recovered 91 to 96% of the gain. At B the plan's test for "most of the gain is a baseline effect" is met: ML ChEst helps against MMSE and ties with DFT. At C and D the verdict against DFT is inconclusive.
- **Small, weak signals (E) and fast movement (F): more remains.** ML ChEst helps against both MMSE and DFT. Against RKHS it is inconclusive.
- **Very short echoes (A): nothing was settled** for ML ChEst.
- **No single point showed ML ChEst helping against all three classical methods.** By the plan's rule, an advantage of its own is not shown.
- **No harm was found**, including at F, where Doppler is above the model card's 300 Hz training range. Six points cannot rule harm out elsewhere.

## Block error rates

Lower is better. 600 channel draws, 2 slots each.

| Point | Setting | MMSE | RKHS | DFT | ML ChEst | True channel |
|---|---|---:|---:|---:|---:|---:|
| A | 30 ns, 10 Hz, 100 PRB, MCS 19, 7.5 dB | 20.8% | 18.8% | 20.2% | 18.0% | 17.3% |
| B | 300 ns, 100 Hz, 100 PRB, MCS 19, 7.5 dB | 25.7% | 14.3% | 11.6% | 11.0% | 8.7% |
| C | 900 ns, 100 Hz, 100 PRB, MCS 19, 8.5 dB | 21.1% | 8.0% | 5.8% | 4.2% | 1.2% |
| D | 300 ns, 100 Hz, 100 PRB, MCS 27, 15 dB | 50.8% | 25.5% | 13.0% | 11.6% | 8.3% |
| E | 300 ns, 100 Hz, 4 PRB, MCS 4, -4 dB | 27.5% | 24.1% | 29.3% | 21.3% | 11.1% |
| F | 100 ns, 400 Hz, 100 PRB, MCS 19, 7.5 dB | 23.2% | 21.7% | 21.8% | 18.2% | 17.9% |

## Verdicts

Each cell gives the verdict, then the drop in block error rate in percentage points, with its interval corrected for all comparisons in the family.

**Primary: does ML ChEst deliver more than each classical method?**

| Point | Against MMSE | Against RKHS | Against DFT |
|---|---|---|---|
| A | inconclusive, 2.8 [1.2, 4.6] | inconclusive, 0.7 [-0.3, 2.0] | inconclusive, 2.2 [0.8, 3.8] |
| B | **help**, 14.7 [11.2, 18.4] | inconclusive, 3.3 [1.7, 5.1] | **tie**, 0.6 [-0.3, 1.6] |
| C | **help**, 16.9 [12.9, 21.2] | inconclusive, 3.8 [2.0, 6.0] | inconclusive, 1.6 [0.5, 2.9] |
| D | **help**, 39.2 [33.8, 44.5] | **help**, 13.9 [10.4, 17.6] | inconclusive, 1.4 [0.4, 2.6] |
| E | **help**, 6.2 [4.2, 8.6] | inconclusive, 2.8 [1.2, 4.7] | **help**, 8.1 [5.7, 10.7] |
| F | **help**, 5.0 [3.2, 6.9] | inconclusive, 3.5 [1.9, 5.3] | **help** (borderline), 3.7 [2.1, 5.4] |

**Secondary: do RKHS and DFT deliver more than MMSE?**

| Point | RKHS against MMSE | DFT against MMSE |
|---|---|---|
| A | inconclusive, 2.0 [0.7, 3.6] | **tie**, 0.6 [-0.4, 1.7] |
| B | **help**, 11.4 [8.4, 14.7] | **help**, 14.1 [10.7, 17.6] |
| C | **help**, 13.1 [9.7, 16.7] | **help**, 15.3 [11.7, 19.3] |
| D | **help**, 25.3 [20.9, 29.8] | **help**, 37.8 [32.7, 42.9] |
| E | inconclusive, 3.4 [1.5, 5.5] | inconclusive, -1.8 [-3.4, -0.3] |
| F | inconclusive, 1.5 [0.1, 3.0] | inconclusive, 1.3 [0.1, 2.7] |

## How to read this

- **Inconclusive does not mean equal.** To count as *help*, a gain must be shown to exceed 2 points, not just zero. ML ChEst had the lowest block error rate of the four estimators at every point, and in 16 of 18 comparisons the whole interval is above zero. Many of its gains are probably real but too small to pass our bar.
- **F against DFT is borderline** (adjusted p = 0.043). We repeated the analysis with 20 resampling seeds: this verdict was *help* in 19 and *inconclusive* in 1. All the others never changed. That check was not in the plan.
- **The share of the gain recovered** (the drop from MMSE to DFT, divided by the drop from MMSE to ML ChEst) is a description, not a tested outcome.

## Limits

- One simulator, six points, one layer and one laptop GPU. This is NVIDIA's released PyTorch model, not the native version in cuPHY, and nothing was sent over the air.
- NVIDIA's own GPU reference test for this model does not pass on this laptop. In our check on realistic channels, rounding changed channel error by at most 0.04 dB.
- DFT is in NVIDIA's simulator, but not in the cuPHY estimator list we read. RKHS is in that list.
- Nothing here measures speed or cost.

## Reproduce

[`runs/`](runs/) holds the 24 raw files. Each records its command, seeds, GPU, versions and commits: TESSERON `5231592`, NVIDIA Aerial `1e1dc27`. From the repository root, with no GPU needed:

```bash
python -m bench.analysis "bench/results/confirmation_1/runs/*.json" \
  --baselines mmse,rkhs,dft --margin 0.02 --genie-max-bler 0.2

python -m bench.analysis "bench/results/confirmation_1/runs/*.json" \
  --candidate mmse --baselines rkhs,dft --margin 0.02 --genie-max-bler 0.2
```

The second command makes MMSE the candidate, so that both secondary comparisons are corrected as one family. Its signs are therefore reversed: `harm` there means that RKHS or DFT helps. The reports are saved as [`primary.json`](primary.json) and [`secondary.json`](secondary.json).
