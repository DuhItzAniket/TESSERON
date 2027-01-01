# Confirmation run 1: plan fixed before the data

Written and committed before any run with seeds from 100000. Results go in a separate file, whatever they show.

## Question

How much of the neural estimator's gain over Aerial's standard classical method (MMSE) remains against two stronger classical methods in the same simulator, RKHS and DFT?

## What the exploratory runs suggested

Seeds below 100000, 60 draws per point:

1. ML ChEst clearly beat MMSE at medium and long delay spread.
2. At 100 PRB, no clear difference between ML ChEst and RKHS or DFT.
3. At 4 PRB and low SNR, ML ChEst beat both MMSE and DFT. RKHS was not run there.
4. At very short delay spread, any differences were small.

These are expectations to test, not results.

## Test points

One layer, 4 receive antennas, pilots in symbols 3 and 12, no retransmissions, simulator TDL channels.

| Point | LLS case | Channel | Delay spread | Doppler | PRB | MCS | SNR |
|---|---|---|---:|---:|---:|---:|---:|
| A | 7912 | TDL-A | 30 ns | 10 Hz | 100 | 19 | 7.5 dB |
| B | 7914 | TDL-C | 300 ns | 100 Hz | 100 | 19 | 7.5 dB |
| C | 7914, delays x3 | TDL-C | 900 ns | 100 Hz | 100 | 19 | 8.5 dB |
| D | 7914 | TDL-C | 300 ns | 100 Hz | 100 | 27 | 15 dB |
| E | 7914 | TDL-C | 300 ns | 100 Hz | 4 | 4 | -4 dB |
| F | 7913 | TDL-B | 100 ns | 400 Hz | 100 | 19 | 7.5 dB |

Point F was not explored at this MCS. It is included because its Doppler is above the 300 Hz in the model card's training range.

## Fixed settings

- **Arms:** `mmse`, `rkhs`, `dft`, `ml`, `genie` (the true channel), all on identical received slots.
- **Sample:** 600 independent channel draws per point, 2 slots each. Seeds 100000 to 100599 at every point, run in four blocks of 150.
- **Outcome:** transport block error rate. Nothing else is an outcome.
- **Primary comparisons:** ML ChEst against MMSE, RKHS and DFT at all six points, corrected together (Holm, family-wise error 0.05).
- **Secondary comparisons:** RKHS and DFT against MMSE, corrected as a second family.
- **Tie margin:** 0.02 block error rate.
- **Receiver limit:** a point is dropped if the true-channel receiver fails more than 20% of blocks.
- **Precision:** single precision, with TF32 shortcuts off.
- **Stopping:** the sample size is fixed. No analysis until all blocks are complete. A block that crashes is rerun with the same seeds, and that is reported.

## How the outcome will be read

- *Most of the gain is a baseline effect* only if ML ChEst helps against MMSE **and** is a tie against RKHS or DFT at the same point.
- *The neural estimator has its own advantage* where it helps against all three classical methods.
- `inconclusive` is reported as inconclusive, never as a tie.

## Known limits

- This tests NVIDIA's released PyTorch model inside the simulator, not native cuPHY, and not over the air.
- NVIDIA's GPU reference test for this model does not pass on this laptop GPU with PyTorch 2.16. On realistic channels, rounding changed channel error by at most 0.04 dB in our check.
- The Aerial checkout is reported as modified because the model's weight files were downloaded separately. Each matched the SHA-256 in NVIDIA's repository.
- RKHS is an option in production cuPHY. DFT is in the simulator, but not in the cuPHY estimator list we read.
- Simulator run time says nothing about the cost of a production implementation.
