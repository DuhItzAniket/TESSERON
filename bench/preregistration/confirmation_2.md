# Confirmation run 2: plan fixed before the data

Written and committed before any run with seeds from 200000. Results go in a separate file, whatever they show.

## Question

Suppose an operator picks a classical method from the signal's width alone: **RKHS for narrow signals, DFT for wide ones**. Does NVIDIA's neural estimator still deliver clearly more data?

## Why this question

[Run 1](../results/confirmation_1/README.md) showed that the size of the neural gain depends on the classical rival. Further exploratory runs (60 draws per setting, seeds below 100000) suggested:

1. DFT stays within a few points of the neural estimator on wide signals, including full band, very long echoes and two layers.
2. RKHS matches it, or does slightly better, on narrow signals with short echoes.
3. RKHS does worse on narrow signals with long echoes, so the rule should fail there.
4. No setting showed clear harm from the neural estimator.

These are expectations to test. The rule was chosen after seeing run 1 and those exploratory runs, so only the new data below counts as evidence for it.

## The rule

`chosen` is RKHS up to 16 PRB and DFT above. Only 4, 100 and 273 PRB are tested, so this run says nothing about where between 4 and 100 PRB to switch.

## Test points

4 receive antennas, pilots in symbols 3 and 12, no retransmissions, simulator TDL channels.

| Point | LLS case | Channel | Delay spread | Doppler | PRB | Layers | MCS | SNR | Rule picks | Why |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|
| G | 7912 | TDL-A | 30 ns | 10 Hz | 4 | 1 | 4 | -3.5 dB | RKHS | Best chance of finding harm |
| H | 7914 | TDL-C | 300 ns | 100 Hz | 4 | 1 | 4 | -4 dB | RKHS | Run 1 point E, which was inconclusive against RKHS |
| I | 7914, delays x3 | TDL-C | 900 ns | 100 Hz | 4 | 1 | 4 | -4 dB | RKHS | Expected failure of the rule |
| J | 7914 | TDL-C | 300 ns | 100 Hz | 273 | 1 | 27 | 15.5 dB | DFT | Full band |
| K | 7914, delays x5 | TDL-C | 1500 ns | 100 Hz | 100 | 1 | 19 | 8 dB | DFT | Very long echoes |
| L | 7914 | TDL-C | 300 ns | 100 Hz | 100 | 2 | 27 | 20 dB | DFT | Two layers |
| M | 7913 | TDL-B | 100 ns | 400 Hz | 100 | 1 | 19 | 8 dB | DFT | Near run 1 point F, which was borderline against DFT |

## Fixed settings

- **Arms:** `rkhs`, `dft`, `ml`, `genie` (the true channel), all on identical received slots. MMSE is left out because run 1 settled it at most points, and this saves time.
- **Sample:** 2400 independent channel draws per point, 2 slots each. Seeds 200000 to 202399 at every point, in eight blocks of 300.
- **Outcome:** transport block error rate. Nothing else is an outcome.
- **Primary comparisons:** ML ChEst against `chosen` at all seven points, corrected together (Holm, family-wise error 0.05).
- **Secondary comparisons:** `chosen` against `other` at all seven points, as a second family. This tests whether the rule picks the better of the two.
- **Tie margin:** 0.02 block error rate, as in run 1.
- **Receiver limit:** a point is dropped if the true-channel receiver fails more than 20% of blocks.
- **Precision:** single precision, with TF32 shortcuts off.
- **Stopping:** the sample size is fixed. No analysis until all blocks are complete. The run may be paused and resumed between blocks. A block that crashes or is interrupted is rerun with the same seeds, and that is reported.

```bash
python -m bench.analysis "<files>" --width-rule 16:rkhs,dft --candidate ml --baselines chosen \
  --margin 0.02 --genie-max-bler 0.2

python -m bench.analysis "<files>" --width-rule 16:rkhs,dft --candidate chosen --baselines other \
  --margin 0.02 --genie-max-bler 0.2
```

**Why 2400 draws.** In earlier runs the paired difference against the chosen method varied by about 14 points from draw to draw. With 2400 draws, a true gain of about 3 points or more should usually be called *help*, and one of about 1 point or less a *tie*. Gains between those may stay inconclusive.

## How the outcome will be read

- *The simple classical rule is enough* at points where the verdict is `tie` or `harm`.
- *The neural estimator keeps an advantage* at points where the verdict is `help`.
- A general statement is made only if it holds at every point it covers. Otherwise results are given point by point.
- `inconclusive` is reported as inconclusive, never as a tie.

## Known limits

- All the limits of [run 1](confirmation_1.md) apply: one simulator, NVIDIA's released PyTorch model, one laptop GPU, nothing over the air.
- DFT is in NVIDIA's simulator, but not in the cuPHY estimator list we read. An Aerial user could not switch this rule on today.
- Nothing here measures speed or cost.
