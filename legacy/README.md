# Legacy: the earlier simulator and its published figures

Kept for the record. **Do not cite numbers, figures or images from this folder.** [`../CORRECTIONS.md`](../CORRECTIONS.md) explains what was wrong with them.

Why it was moved: the results came from a CPU simulation that used typed-in GPU times, and its comparisons were largely decided by flags and constants. Some of the images are not captures of real runs.

| Folder | What it is |
|---|---|
| `tesseron-bench/` | The old simulator and ablation. No longer part of the build. The GPU times at `src/munich_hil.rs:78-83` are constants, not measurements |
| `samples/` | Output of that simulator. `sample_collima_dtil_calibration.json` is not program output |
| `evidence/` | Logs and images from Colab. The text logs are real runs; `tesseron_*_proof.png` and the proof cards are drawn or re-typed |
| `notebooks/`, `python/` | The Colab notebook and scripts. The notebook's last cell is broken, the exported networks are untrained, and the "Sionna" scripts run no ray tracing |
| `docs/`, `paper/`, `assets/` | Old architecture notes, paper template, banner and diagram |
| `companion_dossiers/` | Old copies of notes from the four companion repositories. Use those repositories instead |

Links inside these files point to their old locations. Private Google Drive links were removed.

To see it as it was published:

```bash
git worktree add ../tesseron-earlier 66a8c5b
```
