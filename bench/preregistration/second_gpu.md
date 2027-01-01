# Second GPU check: plan fixed before the data

Written and committed before any result from the second GPU. Results go in a separate file, whatever they show.

## Question

Confirmation run 1 used one laptop GPU (RTX 4050). Do its results change on a data-centre GPU (A100)?

NVIDIA's GPU reference test for the released model does not pass on the laptop, so this needs checking, not assuming.

## Part 1: NVIDIA's reference cases

Run the 18 reference cases shipped with the model on the A100, in two environments:

- PyTorch 2.11, NVIDIA's locked environment.
- PyTorch 2.16, the version used on the laptop.

Report how many cases miss NVIDIA's limit (relative error 0.005) in each. This separates the GPU from the PyTorch version as the cause of the laptop failures.

## Part 2: confirmation run 1 again, on the A100

- **Same everything except the machine:** the points, arms, settings and seeds of [confirmation run 1](confirmation_1.md), with the same PyTorch version. 600 draws, 2 slots, 24 blocks.
- **This is not new evidence about the estimators.** The seeds are the same, so the draws are not independent of run 1. It only measures the effect of the hardware. The two runs must never be pooled.
- **Main outcome:** for each point and arm, the difference in block error rate between the two GPUs. The GPU effect is called small only if it is under 0.01 for all 30 combinations.
- **Also reported:** the number of slots whose outcome differs, and every primary verdict that changes.
- **Stopping:** the size is fixed. Nothing is compared until all 24 blocks are complete. If the cloud session ends early, only points with all four blocks are reported, and the missing ones are named.

## Known limits

- Two GPUs are not all GPUs.
- The driver, the Python build and the host processor also differ between the machines.
- Blocks run side by side on the A100, so its run times are not a speed measurement.
