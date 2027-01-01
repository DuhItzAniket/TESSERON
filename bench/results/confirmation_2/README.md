# Confirmation run 2: results

Run on 2027-01-01 and 02, following [the plan committed beforehand](../../preregistration/confirmation_2.md). All 56 blocks finished on the first attempt. Nothing was rerun, dropped or added.

<img src="../../../assets/confirmation_2.svg" alt="Block error rate of each estimator at seven test points. The tables below have the same numbers." width="100%"/>

## Answer to the question

*If an operator picks RKHS for narrow signals and DFT for wide ones, does NVIDIA's neural estimator still deliver clearly more data?*

**It depends on the channel. No general statement holds.**

- **Yes at three points (H, I, K).** The gain was 3.6 to 9.1 percentage points. These are narrow signals with medium or long echoes, and a wide signal with very long echoes.
- **No at two points (G, M).** The simple rule is enough there: a narrow signal with very short echoes, and a wide one with short echoes and fast movement.
- **Inconclusive at two points (J, L).** The gain was 1.5 to 1.9 points, right at our 2-point bar. These are the full band and two layers, both with medium echoes.
- **No harm was found**, including at G, chosen as the best chance of finding it. RKHS lost slightly fewer blocks there, by 0.6 points, which counts as a tie.

## Block error rates

Lower is better. 2400 channel draws, 2 slots each. The method the rule picks is in bold.

| Point | Setting | RKHS | DFT | ML ChEst | True channel |
|---|---|---:|---:|---:|---:|
| G | 30 ns, 10 Hz, 4 PRB, MCS 4, -3.5 dB | **15.1%** | 24.4% | 15.7% | 10.2% |
| H | 300 ns, 100 Hz, 4 PRB, MCS 4, -4 dB | **24.3%** | 30.2% | 20.7% | 10.2% |
| I | 900 ns, 100 Hz, 4 PRB, MCS 4, -4 dB | **32.2%** | 29.8% | 23.1% | 4.8% |
| J | 300 ns, 100 Hz, 273 PRB, MCS 27, 15.5 dB | 30.8% | **13.5%** | 12.0% | 8.5% |
| K | 1500 ns, 100 Hz, 100 PRB, MCS 19, 8 dB | 49.5% | **21.1%** | 16.9% | 4.5% |
| L | 300 ns, 100 Hz, 100 PRB, 2 layers, MCS 27, 20 dB | 64.1% | **15.5%** | 13.6% | 4.6% |
| M | 100 ns, 400 Hz, 100 PRB, MCS 19, 8 dB | 12.6% | **12.2%** | 11.1% | 11.2% |

## Verdicts

Each cell gives the verdict, then the drop in block error rate in percentage points, with its interval corrected for all comparisons in the family.

| Point | Primary: ML ChEst against the rule's pick | Secondary: the rule's pick against the other method |
|---|---|---|
| G | **tie**, -0.6 [-1.1, -0.1] | **help**, 9.3 [8.0, 10.7] |
| H | **help**, 3.6 [2.8, 4.4] | **help**, 5.9 [4.9, 7.0] |
| I | **help**, 9.1 [7.9, 10.4] | inconclusive, -2.5 [-3.6, -1.3] |
| J | inconclusive, 1.5 [0.9, 2.1] | **help**, 17.3 [15.5, 19.1] |
| K | **help**, 4.3 [3.3, 5.2] | **help**, 28.4 [26.2, 30.6] |
| L | inconclusive, 1.9 [1.2, 2.7] | **help**, 48.6 [46.1, 51.0] |
| M | **tie**, 1.1 [0.6, 1.6] | **tie**, 0.4 [-0.1, 0.8] |

## Was the rule any good?

Mostly. It picked the clearly better classical method at five of seven points, and the two tied at M. At I it picked the one that lost more blocks, as the plan expected.

Choosing wrongly can cost far more than choosing classical over neural. On wide signals, RKHS lost 17 to 49 more points than DFT at J, K and L.

## What we expected, and what happened

| Expectation in the plan | Result |
|---|---|
| The rule fails at I | It did |
| DFT stays close on wide signals, including very long echoes | **Wrong at K**, where the neural estimator helped by 4.3 points |
| RKHS matches the neural estimator on narrow signals with short echoes | Tie at G |
| No clear harm | None found |

## Limits

- One simulator and seven chosen points. They are not a fair sample of real networks, so the verdicts must not be counted up into a success rate.
- This is NVIDIA's released PyTorch model on one laptop GPU, not the native version in cuPHY. [Run 1 repeated on an A100](../second_gpu/) changed 8 of 36,000 blocks. Run 2 was not repeated there.
- Only 4, 100 and 273 PRB were tested. Where to switch between RKHS and DFT is unknown.
- DFT is in NVIDIA's simulator, but not in the cuPHY estimator list we read. **An Aerial user could not switch this rule on today.** On wide signals, the option in that list (RKHS) did much worse at J, K and L.
- At M, ML ChEst lost no more blocks than the receiver given the true channel. That receiver is a reference, not a strict limit: it knows the channel only at the pilot symbols and still estimates the noise itself.
- Nothing here measures speed or cost.

## Reproduce

[`runs/`](runs/) holds the 56 raw files. Each records its command, seeds, GPU, versions and commits: TESSERON `f8abfe0`, NVIDIA Aerial `1e1dc27`. From the repository root, with no GPU needed:

```bash
python -m bench.analysis "bench/results/confirmation_2/runs/*.json" --width-rule 16:rkhs,dft \
  --candidate ml --baselines chosen --margin 0.02 --genie-max-bler 0.2

python -m bench.analysis "bench/results/confirmation_2/runs/*.json" --width-rule 16:rkhs,dft \
  --candidate chosen --baselines other --margin 0.02 --genie-max-bler 0.2
```

The reports are saved as [`primary.json`](primary.json) and [`secondary.json`](secondary.json). They were made with NumPy 1.26. NumPy 2.6 draws some different resamples, which moved intervals by less than 0.03 points and changed no verdict in either run.
