"""Draw block error rate per test point and arm, from an analysis report.

  python -m bench.figure bench/results/confirmation_1/primary.json assets/confirmation_1.svg
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

SANS = "Inter, Segoe UI, Helvetica Neue, Arial, sans-serif"
# Arm: label, colour, shape. Shape and colour both carry identity.
ARMS = {
    "genie": ("True channel (not possible in practice)", "#E2E8F0", "ring"),
    "mmse": ("MMSE", "#EC4899", "square"),
    "rkhs": ("RKHS", "#A855F7", "diamond"),
    "dft": ("DFT", "#38BDF8", "triangle"),
    "ml": ("ML ChEst (neural)", "#76B900", "circle"),
}
LEFT, RIGHT, TOP, ROW = 330, 1200, 150, 58


def rates(report: dict) -> list[tuple[dict, dict[str, float]]]:
    """Block error rate of every arm at every point, in the report's order."""
    points: dict[str, tuple[dict, dict[str, float]]] = {}
    for c in report["comparisons"]:
        _, bler = points.setdefault(json.dumps(c["point"]), (c["point"], {}))
        bler |= {c["candidate"]: c["bler_candidate"], c["baseline"]: c["bler_baseline"], "genie": c["bler_genie"]}
    return list(points.values())


def mark(shape: str, colour: str, x: float, y: float, title: str = "") -> str:
    ring = 'stroke="#0B0F14" stroke-width="2"'
    tip = f"<title>{title}</title>"
    if shape == "ring":
        return f'<circle cx="{x:.1f}" cy="{y}" r="6" fill="#0B0F14" stroke="{colour}" stroke-width="2">{tip}</circle>'
    if shape == "circle":
        return f'<circle cx="{x:.1f}" cy="{y}" r="8" fill="{colour}" {ring}>{tip}</circle>'
    corners = {
        "square": [(-7, -7), (7, -7), (7, 7), (-7, 7)],
        "diamond": [(0, -9), (9, 0), (0, 9), (-9, 0)],
        "triangle": [(0, -9), (9, 7), (-9, 7)],
    }[shape]
    path = " ".join(f"{x + dx:.1f},{y + dy}" for dx, dy in corners)
    return f'<polygon points="{path}" fill="{colour}" {ring}>{tip}</polygon>'


def draw(report: dict) -> str:
    rows = rates(report)
    bottom = TOP + ROW * len(rows)
    top_rate = max(max(bler.values()) for _, bler in rows)
    ticks = range(0, int(top_rate * 10) + 2)
    scale = (RIGHT - LEFT) / (ticks[-1] / 10)
    draws = report["comparisons"][0]["draws"]
    text = f'font-family="{SANS}"'
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 {bottom + 62}" width="1280" height="{bottom + 62}" '
        'role="img" aria-label="Block error rate of each channel estimator at each test point. Lower is better.">',
        f'<rect width="1280" height="{bottom + 62}" rx="12" fill="#0B0F14"/>',
        f'<text x="44" y="46" {text} font-size="24" font-weight="800" fill="#FFFFFF">Blocks lost with each estimator</text>',
        f'<text x="44" y="71" {text} font-size="14" fill="#94A3B8">Further left is better. '
        f"Same received signals for every method, {draws} channel draws per row.</text>",
    ]
    x = 50
    for label, colour, shape in ARMS.values():
        out.append(mark(shape, colour, x, 105))
        out.append(f'<text x="{x + 16}" y="110" {text} font-size="14" fill="#E2E8F0">{label}</text>')
        x += 50 + 7.6 * len(label)
    for t in ticks:
        tx = LEFT + t / 10 * scale
        out.append(f'<line x1="{tx:.1f}" y1="{TOP - 12}" x2="{tx:.1f}" y2="{bottom}" stroke="#1E293B"/>')
        out.append(f'<text x="{tx:.1f}" y="{bottom + 22}" {text} font-size="13" fill="#94A3B8" text-anchor="middle">{t * 10}%</text>')
    out.append(
        f'<text x="{(LEFT + RIGHT) / 2}" y="{bottom + 46}" {text} font-size="13" fill="#94A3B8" '
        'text-anchor="middle">Share of data blocks lost (block error rate)</text>'
    )
    for i, (p, bler) in enumerate(rows):
        y = TOP + ROW * i + ROW // 2
        name = f"{chr(65 + i)}  {round(p['rms_delay_ns'], -1):.0f} ns echoes, {p['doppler_hz']:g} Hz"
        detail = f"{p['prb']} PRB, MCS {p['mcs']}, {p['snr_db']:g} dB".replace("-", "\u2212")
        out.append(f'<text x="44" y="{y - 3}" {text} font-size="15" font-weight="700" fill="#F8FAFC">{name}</text>')
        out.append(f'<text x="64" y="{y + 16}" {text} font-size="12.5" fill="#94A3B8">{detail}</text>')
        xs = [LEFT + v * scale for v in bler.values()]
        out.append(f'<line x1="{min(xs):.1f}" y1="{y}" x2="{max(xs):.1f}" y2="{y}" stroke="#334155" stroke-width="2"/>')
        for arm, (label, colour, shape) in ARMS.items():
            out.append(mark(shape, colour, LEFT + bler[arm] * scale, y, f"{label}: {bler[arm]:.2%}"))
    return "\n".join([*out, "</svg>"]) + "\n"


if __name__ == "__main__":
    source, target = map(Path, sys.argv[1:])
    target.write_text(draw(json.loads(source.read_text(encoding="utf-8"))), encoding="utf-8", newline="\n")
