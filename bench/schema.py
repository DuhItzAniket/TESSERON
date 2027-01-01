"""Validation of one result file (`args`, `info`, `records`, optional `provenance`).

`run.schema.json` describes the shape for other tools. This module also checks what a
JSON schema cannot: pairing, duplicates and the exploration/confirmation seed split.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

from . import CONFIRMATION_SEED_START

RECORD_KEYS = ("arm", "snr_db", "seed", "slot", "tb_error", "cb_errors", "h_err", "h_ref", "post_eq_sinr_db")
INFO_KEYS = ("profile", "doppler_hz", "rms_delay_ns", "rx", "layers", "prb", "code_blocks", "tbs")
ARGS_KEYS = ("case", "arms", "seeds", "seed0", "slots", "precision")


class ResultError(ValueError):
    """The result file cannot be used for paired analysis."""


def phase_of(seeds) -> str:
    """Return 'exploration' or 'confirmation'; refuse a mixture."""
    seeds = set(seeds)
    if not seeds:
        raise ResultError("no seeds")
    low = {s for s in seeds if s < CONFIRMATION_SEED_START}
    if low and low != seeds:
        raise ResultError(
            f"exploration seeds (<{CONFIRMATION_SEED_START}) and confirmation seeds are mixed: "
            f"{len(low)} below, {len(seeds) - len(low)} at or above"
        )
    return "exploration" if low else "confirmation"


def _require(mapping, keys, where: str) -> None:
    if not isinstance(mapping, dict):
        raise ResultError(f"{where} must be an object")
    missing = [k for k in keys if k not in mapping]
    if missing:
        raise ResultError(f"{where} is missing {missing}")


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def validate(data: dict, source: str = "result") -> dict:
    """Raise ResultError unless `data` is a complete paired run. Returns `data`."""
    _require(data, ("args", "info", "records"), source)
    _require(data["args"], ARGS_KEYS, f"{source}: args")
    _require(data["info"], INFO_KEYS, f"{source}: info")
    records = data["records"]
    if not isinstance(records, list) or not records:
        raise ResultError(f"{source}: records must be a non-empty list")

    cells: Counter = Counter()
    for i, r in enumerate(records):
        where = f"{source}: record {i}"
        _require(r, RECORD_KEYS, where)
        if not isinstance(r["arm"], str) or not r["arm"]:
            raise ResultError(f"{where}: arm must be a name")
        if not _is_int(r["seed"]) or not _is_int(r["slot"]) or min(r["seed"], r["slot"]) < 0:
            raise ResultError(f"{where}: seed and slot must be non-negative integers")
        if r["tb_error"] not in (0, 1):
            raise ResultError(f"{where}: tb_error must be 0 or 1, got {r['tb_error']!r}")
        if not isinstance(r["snr_db"], (int, float)) or not math.isfinite(r["snr_db"]):
            raise ResultError(f"{where}: snr_db must be finite")
        cells[(r["snr_db"], r["seed"], r["slot"], r["arm"])] += 1

    repeated = [k for k, n in cells.items() if n > 1]
    if repeated:
        raise ResultError(f"{source}: duplicate (snr, seed, slot, arm), e.g. {repeated[0]}")
    arms = {k[3] for k in cells}
    slots = {k[:3] for k in cells}
    if len(cells) != len(arms) * len(slots):
        gap = next((s, a) for s in sorted(slots) for a in sorted(arms) if (*s, a) not in cells)
        raise ResultError(f"{source}: not paired, arm {gap[1]!r} has no record at (snr, seed, slot) {gap[0]}")
    per_draw = Counter((snr, seed) for snr, seed, _ in slots)
    if len(set(per_draw.values())) != 1:
        raise ResultError(f"{source}: channel draws have different slot counts")
    phase_of(k[1] for k in cells)
    return data


def load(path) -> dict:
    path = Path(path)
    return validate(json.loads(path.read_text(encoding="utf-8")), path.name)
