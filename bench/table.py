"""One row per test point, with every arm's block error rate.

  python -m bench.table results/*.json
  python -m bench.table results/*.json --channel-error

For reading a grid at a glance. It draws no conclusions; use bench.analysis for those.
"""

from __future__ import annotations

import argparse

from . import schema
from .analysis import Point, channel_error_db, collect, expand

ARM_ORDER = ("ml", "mmse", "dft", "rkhs", "genie")


def _mcs(point: Point) -> str:
    return "catalog" if point.key["mcs"] is None else str(point.key["mcs"])


def _order(point: Point):
    k = point.key
    return (k["profile"], k["rms_delay_ns"], k["doppler_hz"], k["layers"], k["prb"], k["mcs"] or -1, k["snr_db"])


def to_markdown(runs: list[dict], channel_error: bool = False) -> str:
    """Block error rate per arm, or with `channel_error` the channel error in dB (never for the genie)."""
    phase, points = collect(runs)
    present = {arm for p in points for arm in (p.h_err if channel_error else p.tb_error)}
    arms = [a for a in ARM_ORDER if a in present] + sorted(present - set(ARM_ORDER))

    def cell(point: Point, arm: str) -> str:
        if channel_error:
            value = channel_error_db(point, arm)
            return "-" if value is None else f"{value:.1f}"
        errors = point.tb_error.get(arm)
        return "-" if errors is None else f"{errors.mean():.3f}"

    what = "Channel error in dB (lower is better)" if channel_error else "Block error rate (lower is better)"
    lines = [f"{what}, {phase} seeds. No verdicts: see bench.analysis.", ""]
    if channel_error:
        lines[1:1] = ["The true-channel arm is left out because the harness does not record its own error."]
    left = ["Channel", "Delay ns", "Doppler Hz", "Layers", "PRB", "MCS", "Precision", "SNR dB", "Draws x slots"]
    lines += ["| " + " | ".join(left + arms) + " |", "|---" + "|---:" * (len(left) + len(arms) - 1) + "|"]
    for p in sorted(points, key=_order):
        k = p.key
        slots = next(iter(p.tb_error.values())).shape[1]
        row = [k["profile"], f"{k['rms_delay_ns']:.0f}", f"{k['doppler_hz']:g}", k["layers"], k["prb"], _mcs(p),
               k["precision"], f"{k['snr_db']:g}", f"{len(p.seeds)} x {slots}", *(cell(p, a) for a in arms)]
        lines.append("| " + " | ".join(map(str, row)) + " |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="One row per test point, every arm's block error rate")
    ap.add_argument("runs", nargs="+", help="result files or glob patterns")
    ap.add_argument("--channel-error", action="store_true", help="show channel error in dB instead of block errors")
    args = ap.parse_args(argv)
    print(to_markdown([schema.load(p) for p in expand(args.runs)], args.channel_error))


if __name__ == "__main__":
    main()
