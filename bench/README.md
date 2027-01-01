# bench

Compares channel estimators inside the link-level simulator (LLS) of NVIDIA Aerial. Every estimator gets the same data, channel and noise.

| File | Job |
|---|---|
| `harness/paired_chest.py` | Runs the simulator. Unmodified copy; version in `harness/VERSION.json` |
| `run.py` | Calls the harness, checks the result, and records GPU, versions, commits and command |
| `schema.py`, `run.schema.json` | Define and check the result format |
| `analysis.py` | Statistics and verdicts |
| `table.py` | One row per test point with every arm's block error rate |
| `figure.py` | Draws the results figure from an analysis report |
| `preregistration/` | Plans, committed before the data |
| `results/` | Published runs, reports and what they show |

## Run

You need NVIDIA's Aerial source with its LLS environment, and an NVIDIA GPU. From the repository root:

```bash
python -m bench.run --lls-dir ~/acar/simulators/lls --python ~/venv/bin/python \
  --phase exploration --out results/ds300.json -- \
  --case 7914 --mcs 19 --prb 100 --offsets=6,7.5 --arms mmse,dft,ml,genie \
  --seeds 60 --slots 4 --seed0 2000

python -m bench.analysis results/ds300.json --candidate ml --baselines mmse,dft \
  --margin 0.02 --genie-max-bler 0.1
```

To read a whole grid at a glance, without verdicts:

```bash
python -m bench.table results/*.json                  # block error rates
python -m bench.table results/*.json --channel-error  # channel error in dB
```

The numbers above are examples, not the study's settings. Analysis and tables need only Python 3.11 and NumPy.

## Rules the code enforces

- **Seeds.** Below 100000 is exploration, from 100000 is confirmation. A file or an analysis that mixes them is refused.
- **Pairing.** Every arm must have every draw and slot. Gaps and duplicates are refused.
- **Confirmation** needs a clean, committed checkout, one harness version throughout, and a complete record of commits, GPU and versions. If a check fails, the run stops and prints the reason. Exploration runs continue, with a warning and the reason saved under `provenance.problems`.
- **Margins** have no default. Choose them before the confirmation run.
- Results are never overwritten.

## How a verdict is reached

1. Average the slots of each channel draw. The draw is the unit, because its slots share one channel.
2. Subtract: baseline block error rate minus candidate block error rate. Above zero, the candidate delivers more.
3. Resample the draws to get p-values and intervals.
4. Correct with Holm over every test in the report: help, harm and tie, at every point, against every baseline.

| Verdict | Meaning |
|---|---|
| `help` | The gain exceeds the margin |
| `harm` | The loss exceeds the margin |
| `tie` | The difference is smaller than the margin. This needs evidence too |
| `inconclusive` | Not enough evidence for any of these. **Not a tie** |
| `receiver_limited` | Even the true-channel receiver fails too often, so the point says nothing about estimators |
| `unchecked` | No true-channel arm was run |

The `saturated` flag marks points where both arms always pass or always fail.

## Two fields that are easy to misread

- **`post_eq_sinr_db` is not comparable between arms.** In the pilot files, estimated-channel arms often report a higher value than the true-channel arm, which still never lost a block that they decoded. The analysis refuses it as an outcome.
- **The `genie` arm's `h_err` is the MMSE estimator's error**, not its own. It is dropped on loading, so no table or comparison can show it.

## Tests

```bash
pip install -e ".[test]"
pytest
```

`test_calibration.py` simulates identical estimators thousands of times and checks that a 5% test is wrong about 5% of the time. A studentised bootstrap was tried first and rejected: with 30 draws it was wrong up to 12% of the time.
