"""Compare two runs of the same draws on two GPUs. The plan is in preregistration/second_gpu.md.

  python -m bench.compare_gpu --first "runs_a/*.json" --second "runs_b/*.json" --out second_gpu.json

Both sides must hold exactly the same points, arms, draws and slots. They repeat the same random
draws, so they are never pooled: this measures the hardware, not the estimators.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import analysis, schema
from .schema import ResultError

LIMIT = 0.01  # a GPU effect is small only if every block error rate moves by less than this
PRIMARY = ("ml", ["mmse", "rkhs", "dft"])


def compare(first: list[dict], second: list[dict], settings: analysis.Settings, limit: float = LIMIT) -> dict:
    sides = [{json.dumps(p.key, sort_keys=True): p for p in analysis.collect(runs)[1]} for runs in (first, second)]
    if sides[0].keys() != sides[1].keys():
        raise ResultError("the two runs do not cover the same points")
    rows = []
    for key, a in sides[0].items():
        b = sides[1][key]
        if a.seeds != b.seeds or a.tb_error.keys() != b.tb_error.keys():
            raise ResultError(f"the two runs do not share the same draws and arms at {a.key}")
        for arm, x in a.tb_error.items():
            y = b.tb_error[arm]
            if x.shape != y.shape:
                raise ResultError(f"the two runs do not share the same slots at {a.key}")
            rows.append({"point": a.key, "arm": arm, "slots": int(x.size),
                         "bler_first": float(x.mean()), "bler_second": float(y.mean()),
                         "difference": float(y.mean() - x.mean()), "slots_changed": int(np.count_nonzero(x != y))})
    reports = [analysis.analyse(runs, PRIMARY[0], PRIMARY[1], settings)["comparisons"] for runs in (first, second)]
    name = lambda c: (json.dumps(c["point"], sort_keys=True), c["baseline"])  # noqa: E731
    other = {name(c): c for c in reports[1]}
    verdicts = [{"point": c["point"], "baseline": c["baseline"], "first": c["verdict"],
                 "second": other[name(c)]["verdict"], "difference_first": c["difference"],
                 "difference_second": other[name(c)]["difference"]} for c in reports[0]]
    worst = max(abs(r["difference"]) for r in rows)
    return {
        "limit": limit, "small_effect": worst < limit, "largest_difference": worst,
        "slots": sum(r["slots"] for r in rows), "slots_changed": sum(r["slots_changed"] for r in rows),
        "verdicts_changed": sum(v["first"] != v["second"] for v in verdicts),
        "environments": [sorted({json.dumps(r["provenance"]["environment"], sort_keys=True) for r in runs if "provenance" in r})
                         for runs in (first, second)],
        "arms": rows, "verdicts": verdicts,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--first", required=True)
    ap.add_argument("--second", required=True)
    ap.add_argument("--margin", type=float, default=0.02)
    ap.add_argument("--genie-max-bler", type=float, default=0.2)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    runs = [[schema.load(p) for p in analysis.expand([g])] for g in (args.first, args.second)]
    report = compare(*runs, analysis.Settings(margin=args.margin, genie_max_bler=args.genie_max_bler))
    for r in report["arms"]:
        p = r["point"]
        print(f"{p['profile']} {p['rms_delay_ns']:.0f} ns {p['prb']} PRB MCS {p['mcs']} {r['arm']:5s} "
              f"{r['bler_first']:.4f} {r['bler_second']:.4f} {r['difference']:+.4f} changed {r['slots_changed']}/{r['slots']}")
    for v in report["verdicts"]:
        if v["first"] != v["second"]:
            print("VERDICT CHANGED", v)
    print({k: report[k] for k in ("small_effect", "largest_difference", "slots", "slots_changed", "verdicts_changed", "environments")})
    if args.out:
        args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
