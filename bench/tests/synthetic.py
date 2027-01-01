"""Synthetic runs with known answers, in the harness's result format."""

from __future__ import annotations

import numpy as np

ARGS = {"case": 7914, "arms": "", "seeds": 0, "seed0": 0, "slots": 0, "precision": "fp32", "mcs": 19,
        "mcs_table": 0, "layers": 1, "prb": 100, "doppler": None, "delay_scale": 1.0}
INFO = {"profile": "TDLC300-100-Low", "doppler_hz": 100.0, "rms_delay_ns": 300.0, "cfo_hz": 0.0, "delay_s": 0.0,
        "rx": 4, "layers": 1, "prb": 100, "dmrs_symbols": [3, 12], "qm": 6, "code_blocks": 6, "tbs": 44040}


def errors(rng, shape, shift=0.0, threshold=-0.9, spread=1.0):
    """Block errors of two arms, each of `shape` (..., draws, slots).

    Arms share the channel quality of the draw and slot and add private noise. `shift`
    moves the first arm; at zero the two arms have the same distribution.
    """
    *lead, draws, _ = shape
    shared = rng.normal(0, 1, (*lead, draws, 1)) * spread + rng.normal(0, 0.5, shape)

    def arm(offset):
        private = rng.normal(0, 0.35, (*lead, draws, 1)) + rng.normal(0, 0.25, shape)
        return (shared + private + offset < threshold).astype(int)

    return arm(shift), arm(0.0)


def make_run(tb_error, seed0=2000, snr_db=8.0, h_err=None, provenance=None, **info):
    """Build a run from {arm: (draws, slots) array of 0/1}."""
    first = next(iter(tb_error.values()))
    draws, slots = np.shape(first)
    records = [
        {"arm": arm, "snr_db": snr_db, "offset_db": snr_db, "seed": seed0 + s, "slot": t,
         "tb_error": float(grid[s][t]), "cb_errors": float(grid[s][t]),
         "h_err": float((h_err or {}).get(arm, 1.0)), "h_ref": 100.0, "post_eq_sinr_db": 10.0}
        for arm, grid in tb_error.items() for s in range(draws) for t in range(slots)
    ]
    run = {"args": ARGS | {"arms": ",".join(tb_error), "seeds": draws, "seed0": seed0, "slots": slots},
           "info": INFO | info, "records": records}
    if provenance:
        run["provenance"] = provenance
    return run
