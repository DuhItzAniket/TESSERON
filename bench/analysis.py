"""Paired statistics for channel-estimator runs.

The independent unit is the **seed** (one channel draw). Slots inside a draw share the
channel, so they are averaged first and never counted as separate evidence.

For each test point and each baseline, `d` is the paired difference in block error rate,
baseline minus candidate. It equals the gain in the fraction of data delivered, so
d > 0 means the candidate helps. With tie margin m, three one-sided nulls are tested:

  help   rejects  d <= m
  harm   rejects  d >= -m
  tie    rejects  |d| >= m     (two one-sided tests)

Holm's correction covers every one of these tests together. A point where none is
rejected is `inconclusive`. That is never the same as a tie.

p-values and intervals come from a percentile bootstrap over seeds, widened by
sqrt(n/(n-1)). tests/test_calibration.py checks the false-positive rate.

  python -m bench.analysis runs/*.json --candidate ml --baselines mmse,dft \
      --margin 0.02 --genie-max-bler 0.1
"""

from __future__ import annotations

import argparse
import glob
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import schema
from .schema import ResultError

HYPOTHESES = ("help", "harm", "tie")
POINT_ARGS = ("case", "mcs", "mcs_table", "delay_scale", "slots", "precision")
POINT_INFO = ("profile", "doppler_hz", "rms_delay_ns", "cfo_hz", "delay_s", "rx", "layers", "prb", "qm", "tbs")


# Recorded fields that must not be used to rank arms, and why.
NOT_COMPARABLE = {
    "post_eq_sinr_db": "each arm computes it from its own channel estimate, so a worse arm can report a higher value",
}


def require_outcome(name: str) -> str:
    """Only block errors decide a verdict. Anything else is refused with the reason."""
    if name != "tb_error":
        reason = NOT_COMPARABLE.get(name, "only block errors (tb_error) can decide a verdict")
        raise ValueError(f"{name!r} cannot be used to compare arms: {reason}")
    return name


@dataclass
class Settings:
    """Every choice that can change a verdict. Fix these before a confirmation run."""

    margin: float
    genie_max_bler: float
    alpha: float = 0.05
    resamples: int = 100_000
    min_seeds: int = 30
    bootstrap_seed: int = 0
    outcome: str = "tb_error"

    def __post_init__(self) -> None:
        require_outcome(self.outcome)
        if not 0 < self.margin < 1:
            raise ValueError("margin must be between 0 and 1 (a block error rate difference)")
        if not 0 <= self.genie_max_bler <= 1:
            raise ValueError("genie_max_bler must be between 0 and 1")
        if not 0 < self.alpha < 0.5:
            raise ValueError("alpha must be between 0 and 0.5")
        if self.min_seeds < 2:
            raise ValueError("min_seeds must be at least 2")


@dataclass
class Point:
    """One test condition at one SNR. Arrays are (draws, slots), in the same order for every arm.

    `h_err` and `h_ref` leave out the genie arm: the harness stores the MMSE estimator's error there.
    """

    key: dict
    seeds: list[int]
    tb_error: dict[str, np.ndarray]
    h_err: dict[str, np.ndarray]
    h_ref: dict[str, np.ndarray]


@dataclass
class Comparison:
    point: dict
    candidate: str
    baseline: str
    draws: int
    slots_per_draw: int
    bler_candidate: float
    bler_baseline: float
    bler_genie: float | None
    difference: float
    interval: tuple[float, float]
    simultaneous_interval: tuple[float, float]
    nmse_gain_db: float | None
    p: dict[str, float]
    p_holm: dict[str, float] = field(default_factory=dict)
    flags: list[str] = field(default_factory=list)
    verdict: str = ""


# --- statistics -------------------------------------------------------------------------


def bootstrap_means(d: np.ndarray, resamples: int, rng: np.random.Generator) -> np.ndarray:
    """Means of `resamples` resamples of the draws, widened by sqrt(n/(n-1))."""
    d = np.asarray(d, dtype=float)
    n = d.size
    values, counts = np.unique(d, return_counts=True)
    if values.size <= 64:  # block error rates take few values: resample the counts
        means = rng.multinomial(n, counts / n, size=resamples) @ values / n
    else:
        means = np.empty(resamples)
        step = max(1, 2_000_000 // n)
        for start in range(0, resamples, step):
            stop = min(start + step, resamples)
            means[start:stop] = d[rng.integers(0, n, size=(stop - start, n))].mean(axis=1)
    return d.mean() + (means - d.mean()) * math.sqrt(n / (n - 1))


def interval(means: np.ndarray, level: float) -> tuple[float, float]:
    tail = (1 - level) / 2
    low, high = np.quantile(means, [tail, 1 - tail])
    return float(low), float(high)


def p_values(d: np.ndarray, means: np.ndarray, margin: float) -> dict[str, float]:
    """One-sided p-values for help, harm and tie."""
    eps = 1e-12
    size = means.size + 1

    def tail(hits: np.ndarray) -> float:
        return (1 + int(np.count_nonzero(hits))) / size

    # Draws that never differ cannot show how rare a difference is. Since |d| <= 1, a true
    # |mean| >= margin needs at least that share of differing draws, and none would be seen
    # with probability at most (1 - margin)^n. A tie is never claimed more strongly than that.
    unseen = (1 - margin) ** len(d)
    return {
        "help": tail(means <= margin + eps),
        "harm": tail(means >= -margin - eps),
        "tie": max(tail(means >= margin - eps), tail(means <= -margin + eps), unseen),
    }


def holm(p: list[float]) -> list[float]:
    """Holm step-down adjusted p-values, in the input order."""
    order = sorted(range(len(p)), key=p.__getitem__)
    adjusted, running = [0.0] * len(p), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adjusted[i] = running
    return adjusted


def expand(patterns: list[str]) -> list[str]:
    """File names from names and glob patterns (Windows shells do not expand them)."""
    return sorted({p for pattern in patterns for p in (glob.glob(pattern) or [pattern])})


# --- data -------------------------------------------------------------------------------


def collect(runs: list[dict]) -> tuple[str, list[Point]]:
    """Merge validated runs into test points. Same point and new seeds: pooled."""
    if not runs:
        raise ResultError("no runs given")
    phase = schema.phase_of(r["seed"] for run in runs for r in run["records"])
    harnesses = {run.get("provenance", {}).get("harness_sha256") for run in runs}
    if phase == "confirmation" and (len(harnesses) != 1 or None in harnesses):
        raise ResultError("confirmation runs must all carry the same harness hash; use bench.run")

    table: dict[tuple, dict] = {}
    for run in runs:
        base = {k: run["args"].get(k) for k in POINT_ARGS} | {k: run["info"].get(k) for k in POINT_INFO}
        for r in run["records"]:
            key = base | {"snr_db": r["snr_db"]}
            cell = table.setdefault(tuple(key.items()), {"key": key, "rows": {}})["rows"]
            where = (r["arm"], r["seed"], r["slot"])
            if where in cell:
                raise ResultError(f"seed {r['seed']} appears twice for the same point and arm {r['arm']!r}")
            cell[where] = r

    points = []
    for entry in table.values():
        rows = entry["rows"]
        arms = sorted({a for a, _, _ in rows})
        estimating = [a for a in arms if a != "genie"]
        seeds = sorted({s for _, s, _ in rows})
        slots = sorted({t for _, _, t in rows})
        if len(rows) != len(arms) * len(seeds) * len(slots):
            raise ResultError(f"arms do not share the same draws and slots at {entry['key']}")

        def grid(name: str, which: list[str]) -> dict[str, np.ndarray]:
            return {a: np.array([[rows[a, s, t][name] for t in slots] for s in seeds], dtype=float) for a in which}

        points.append(
            Point(entry["key"], seeds, grid("tb_error", arms), grid("h_err", estimating), grid("h_ref", estimating))
        )
    return phase, points


@dataclass
class WidthRule:
    """Pick one of two methods from the signal's width alone, before seeing any result."""

    max_prb: int  # at most this many PRB counts as narrow
    narrow: str
    wide: str

    @classmethod
    def parse(cls, text: str) -> WidthRule:
        """Read `16:rkhs,dft`: rkhs up to 16 PRB, dft above."""
        limit, _, arms = text.partition(":")
        names = arms.split(",")
        if not limit.isdigit() or len(names) != 2 or not all(names) or names[0] == names[1]:
            raise ValueError(f"width rule must look like 16:rkhs,dft, got {text!r}")
        return cls(int(limit), *names)

    def apply(self, points: list[Point]) -> None:
        """Add the arms `chosen` and `other` to every point. They reuse recorded results."""
        for p in points:
            pair = (self.narrow, self.wide) if p.key["prb"] <= self.max_prb else (self.wide, self.narrow)
            for name, arm in zip(("chosen", "other"), pair):
                if arm not in p.tb_error:
                    raise ResultError(f"arm {arm!r} is missing at {p.key}")
                if name in p.tb_error:
                    raise ResultError(f"arm name {name!r} is reserved for the width rule")
                for table in (p.tb_error, p.h_err, p.h_ref):
                    table[name] = table[arm]


def channel_error_db(point: Point, arm: str) -> float | None:
    """Channel error relative to channel power, in dB. None for the genie, which has no recorded error."""
    if arm not in point.h_err:
        return None
    error, reference = point.h_err[arm].sum(), point.h_ref[arm].sum()
    return float(10 * np.log10(error / reference)) if error > 0 and reference > 0 else None


def _nmse_gain_db(point: Point, candidate: str, baseline: str) -> float | None:
    """Mean over draws of the paired channel-error gain in dB. Descriptive only."""
    if candidate not in point.h_err or baseline not in point.h_err:
        return None
    with np.errstate(all="ignore"):
        per_draw = 10 * np.log10(point.h_err[baseline].sum(1) / point.h_err[candidate].sum(1))
    return float(per_draw.mean()) if np.isfinite(per_draw).all() else None


# --- analysis ---------------------------------------------------------------------------


def analyse(
    runs: list[dict], candidate: str, baselines: list[str], settings: Settings, rule: WidthRule | None = None
) -> dict:
    """Compare `candidate` with each baseline at every point. Returns a JSON-ready report.

    With `rule`, the names `chosen` and `other` stand for the methods it picks and passes over.
    """
    if not baselines or len(set(baselines)) != len(baselines) or candidate in baselines:
        raise ValueError("give distinct baselines that do not include the candidate")
    phase, points = collect(runs)
    if rule:
        rule.apply(points)
    family = len(points) * len(baselines) * len(HYPOTHESES)
    if settings.alpha / family * (settings.resamples + 1) < 10:
        raise ValueError(f"{family} tests need at least {math.ceil(10 * family / settings.alpha)} resamples")

    rng = np.random.default_rng(settings.bootstrap_seed)
    comparisons: list[Comparison] = []
    for point in points:
        bler = {arm: float(e.mean()) for arm, e in point.tb_error.items()}
        for baseline in baselines:
            for arm in (candidate, baseline):
                if arm not in bler:
                    raise ResultError(f"arm {arm!r} is missing at {point.key}")
            if len(point.seeds) < 2:
                raise ResultError(f"one channel draw cannot be analysed at {point.key}")
            d = (point.tb_error[baseline] - point.tb_error[candidate]).mean(axis=1)
            means = bootstrap_means(d, settings.resamples, rng)
            flags = []
            if "genie" not in bler:
                flags.append("no_genie")
            elif bler["genie"] > settings.genie_max_bler:
                flags.append("genie_fails")
            if len(point.seeds) < settings.min_seeds:
                flags.append("too_few_draws")
            if bler[candidate] == bler[baseline] and bler[candidate] in (0.0, 1.0):
                flags.append("saturated")
            comparisons.append(
                Comparison(
                    point=point.key,
                    candidate=candidate,
                    baseline=baseline,
                    draws=len(point.seeds),
                    slots_per_draw=point.tb_error[candidate].shape[1],
                    bler_candidate=bler[candidate],
                    bler_baseline=bler[baseline],
                    bler_genie=bler.get("genie"),
                    difference=float(d.mean()),
                    interval=interval(means, 1 - settings.alpha),
                    simultaneous_interval=interval(means, 1 - settings.alpha / (len(points) * len(baselines))),
                    nmse_gain_db=_nmse_gain_db(point, candidate, baseline),
                    p=p_values(d, means, settings.margin),
                    flags=flags,
                )
            )

    # Flagged points stay in the family, so dropping them cannot make the others look better.
    adjusted = iter(holm([c.p[h] for c in comparisons for h in HYPOTHESES]))
    for c in comparisons:
        c.p_holm = {h: next(adjusted) for h in HYPOTHESES}
        if "genie_fails" in c.flags:
            c.verdict = "receiver_limited"
        elif "no_genie" in c.flags:
            c.verdict = "unchecked"
        elif "too_few_draws" in c.flags:
            c.verdict = "inconclusive"
        else:
            c.verdict = next((h for h in HYPOTHESES if c.p_holm[h] <= settings.alpha), "inconclusive")
    return {
        "phase": phase,
        "evidence": phase == "confirmation",
        "settings": asdict(settings),
        **({"width_rule": asdict(rule)} if rule else {}),
        "tests_in_family": family,
        "comparisons": [asdict(c) for c in comparisons],
    }


def to_markdown(report: dict) -> str:
    s = report["settings"]
    lines = []
    if not report["evidence"]:
        lines += ["**Exploratory seeds. Use this to choose where to look, not as evidence.**", ""]
    lines += [
        f"Tie margin {s['margin']}, family-wise error {s['alpha']} (Holm over {report['tests_in_family']} tests), "
        f"points dropped when the true-channel receiver exceeds {s['genie_max_bler']} block error rate.",
        "",
        "Gain = baseline minus candidate block error rate; above zero the candidate delivers more. "
        "The interval is corrected for all comparisons.",
        "",
    ]
    if rule := report.get("width_rule"):
        lines += [f"Width rule: `chosen` is {rule['narrow']} up to {rule['max_prb']} PRB and {rule['wide']} above. "
                  "`other` is the one not chosen.", ""]
    lines += [
        "| Channel | Doppler Hz | Delay ns | PRB | Layers | MCS | SNR dB | Candidate vs baseline | Draws x slots "
        "| BLER | Gain | Interval | Verdict | Flags |",
        "|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---|---|---|",
    ]
    for c in report["comparisons"]:
        k, (low, high) = c["point"], c["simultaneous_interval"]
        mcs = "catalog" if k["mcs"] is None else k["mcs"]
        lines.append(
            f"| {k['profile']} | {k['doppler_hz']:g} | {k['rms_delay_ns']:.0f} | {k['prb']} | {k['layers']} | {mcs} "
            f"| {k['snr_db']:g} | {c['candidate']} vs {c['baseline']} | {c['draws']} x {c['slots_per_draw']} "
            f"| {c['bler_candidate']:.3f} vs {c['bler_baseline']:.3f} | {c['difference']:+.3f} "
            f"| [{low:+.3f}, {high:+.3f}] | {c['verdict']} | {', '.join(c['flags'])} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Paired analysis of channel-estimator runs")
    ap.add_argument("runs", nargs="+", help="result files or glob patterns")
    ap.add_argument("--candidate", default="ml")
    ap.add_argument("--baselines", required=True, help="comma-separated arms, e.g. mmse,dft,rkhs")
    ap.add_argument("--margin", type=float, required=True, help="block error rate difference that counts as a tie")
    ap.add_argument("--genie-max-bler", type=float, required=True)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--resamples", type=int, default=100_000)
    ap.add_argument("--min-seeds", type=int, default=30)
    ap.add_argument("--width-rule", type=WidthRule.parse,
                    help="e.g. 16:rkhs,dft adds the arms `chosen` and `other`: rkhs up to 16 PRB, dft above")
    ap.add_argument("--outcome", default="tb_error", help="only tb_error is accepted; others are refused")
    ap.add_argument("--out", type=Path, help="write the full report as JSON")
    args = ap.parse_args(argv)

    paths = expand(args.runs)
    settings = Settings(
        margin=args.margin, genie_max_bler=args.genie_max_bler, alpha=args.alpha,
        resamples=args.resamples, min_seeds=args.min_seeds, outcome=args.outcome,
    )
    report = analyse([schema.load(p) for p in paths], args.candidate, args.baselines.split(","), settings,
                     args.width_rule)
    report["sources"] = [Path(p).name for p in paths]
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(to_markdown(report))


if __name__ == "__main__":
    main()
