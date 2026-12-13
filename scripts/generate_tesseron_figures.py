#!/usr/bin/env python3
"""
Zero-dependency publication-grade IEEE vector SVG figure generator for TESSERON Phase 6 & Phase 7.

Reads live CSV outputs produced by `cargo run --release -p tesseron-bench --bin run_tesseron_ablation`:
- `tesseron_6way_ablation.csv`
- `tesseron_munich_timeseries.csv`
- `tesseron_aerial_e3_ota_replay.csv`

Generates four clean IEEE double-column / single-column vector `.svg` figures:
1. `fig1_munich_fresnel_semantic_cliff.svg` — 200 ms 28 GHz truck blockage trajectory (SINR & Split-ResNet-18 Top-1 accuracy: `Full TESSERON` vs `w/o Kovara` vs `w/o Oktara` vs `w/o Collima`).
2. `fig2_sub250us_stage_latency_budget.svg` — Sub-250 us (mu=2) synchronous critical-path stage breakdown vs. OCUDU Class-B `jBPF` / E3 socket wall (`arXiv:2609.07805`).
3. `fig3_6way_knockout_ablation.svg` — 6-row Leave-One-Out Knockout Ablation across NLoS BLER (%), Outage Duration (ms), and P99 Frame Delivery Latency (ms).
4. `fig4_dual_model_semantic_fidelity.svg` — Dual-workload `Split-ResNet-18` (32 KiB) & `Split-ViT-Tiny` (24 KiB) NLoS accuracy across all 6 ablation variants.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Dict, List


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def esc(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def render_fig1_timeseries(ts_rows: List[Dict[str, str]], out_path: Path) -> None:
    by_var: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for r in ts_rows:
        by_var[r["variant"]].append(r)

    w, h = 860, 440
    pad_l, pad_r, pad_t, pad_b = 72, 32, 54, 56
    pw = w - pad_l - pad_r
    ph = h - pad_t - pad_b

    def x_map(t_ms: float) -> float:
        return pad_l + (t_ms / 200.0) * pw

    def y_acc(acc: float) -> float:
        clamped = max(10.0, min(100.0, acc))
        return pad_t + ph - ((clamped - 10.0) / 90.0) * ph

    styles = [
        ("full_tesseron", "Full TESSERON (Predictive Sub-250 us)", "#0f766e", "3.0", ""),
        ("wo_kovara", "w/o Kovara (Reactive CSI-Only)", "#d97706", "2.2", "6,3"),
        ("wo_collima", "w/o Collima (Uncalibrated Twin)", "#7c3aed", "2.2", "4,3"),
        ("wo_oktara", "w/o Oktara (Unpruned Reliable Stream)", "#dc2626", "2.2", "2,2"),
    ]

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" font-family="Helvetica, Arial, sans-serif">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{w/2:.1f}" y="26" text-anchor="middle" font-size="15" font-weight="bold" fill="#0f172a">28 GHz Munich Truck Fresnel Blockage (t = 83..152 ms): Split-ResNet-18 Top-1 Accuracy</text>',
        # Shaded Fresnel NLoS occlusion window
        f'<rect x="{x_map(83.0):.1f}" y="{pad_t}" width="{x_map(152.0)-x_map(83.0):.1f}" height="{ph}" fill="#fee2e2" opacity="0.55"/>',
        f'<text x="{(x_map(83.0)+x_map(152.0))/2:.1f}" y="{pad_t+18}" text-anchor="middle" font-size="11" font-weight="bold" fill="#991b1b">15 m/s Truck Fresnel NLoS Window (-22 dB LoS Drop)</text>',
    ]

    for y_val in [20, 40, 60, 80, 100]:
        yy = y_acc(float(y_val))
        lines.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{w-pad_r}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<text x="{pad_l-10}" y="{yy+4:.1f}" text-anchor="end" font-size="11" fill="#334155">{y_val}%</text>')

    for t_val in [0, 40, 80, 120, 160, 200]:
        xx = x_map(float(t_val))
        lines.append(f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{pad_t+ph}" stroke="#f1f5f9" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{pad_t+ph+20}" text-anchor="middle" font-size="11" fill="#334155">{t_val} ms</text>')

    lines.append(f'<rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" fill="none" stroke="#475569" stroke-width="1.4"/>')

    for slug, _label, color, sw, dash in styles:
        pts = []
        for r in by_var.get(slug, [])[::2]:
            pts.append(f"{x_map(float(r['time_ms'])):.1f},{y_acc(float(r['resnet18_acc_pct'])):.1f}")
        if pts:
            dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
            lines.append(
                f'<polyline fill="none" stroke="{color}" stroke-width="{sw}"{dash_attr} points="{" ".join(pts)}"/>'
            )

    # Legend
    lx, ly = pad_l + 14, pad_t + ph - 82
    lines.append(f'<rect x="{lx}" y="{ly}" width="275" height="74" rx="4" fill="#ffffff" fill-opacity="0.92" stroke="#cbd5e1"/>')
    for i, (_slug, label, color, sw, dash) in enumerate(styles):
        yy = ly + 16 + i * 16
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(f'<line x1="{lx+10}" y1="{yy-4}" x2="{lx+34}" y2="{yy-4}" stroke="{color}" stroke-width="{sw}"{dash_attr}/>')
        lines.append(f'<text x="{lx+42}" y="{yy}" font-size="10.5" fill="#0f172a">{esc(label)}</text>')

    lines.append(f'<text x="{w/2:.1f}" y="{h-12}" text-anchor="middle" font-size="12" font-weight="bold" fill="#1e293b">Elapsed Time Across 4-Cell 28 GHz Trajectory (ms)</text>')
    lines.append(f'<text x="20" y="{pad_t+ph/2:.1f}" text-anchor="middle" font-size="12" font-weight="bold" fill="#1e293b" transform="rotate(-90 20 {pad_t+ph/2:.1f})">Split-ResNet-18 Top-1 Accuracy (%)</text>')
    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def render_fig2_latency_budget(ab_rows: List[Dict[str, str]], out_path: Path) -> None:
    full = next(r for r in ab_rows if r["slug"] == "full_tesseron")
    wo_ap = next(r for r in ab_rows if r["slug"] == "wo_apsidal")

    w, h = 820, 320
    pad_l, pad_r, pad_t, pad_b = 225, 45, 56, 52
    pw = w - pad_l - pad_r
    max_us = 420.0

    def x_us(u: float) -> float:
        return pad_l + min(u / max_us, 1.0) * pw

    bars = [
        (
            "Full TESSERON (In-Proc AOT)",
            [
                ("Kovara Tap", float(full["kovara_p50_us"]), "#0284c7"),
                ("Kymara FP16 PHY+RBIR", float(full["kymara_p50_us"]), "#0f766e"),
                ("Apsidal Wasm SIMD", float(full["apsidal_p50_us"]), "#16a34a"),
                ("Oktara Prune+Tile", float(full["oktara_p50_us"]), "#2563eb"),
            ],
        ),
        (
            "w/o Apsidal (OCUDU E3/jBPF)",
            [
                ("Kovara Tap", float(wo_ap["kovara_p50_us"]), "#0284c7"),
                ("Kymara FP16 PHY+RBIR", float(wo_ap["kymara_p50_us"]), "#0f766e"),
                ("E3/jBPF IPC Wall", float(wo_ap["apsidal_p50_us"]), "#dc2626"),
                ("Oktara Prune+Tile", float(wo_ap["oktara_p50_us"]), "#2563eb"),
            ],
        ),
    ]

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" font-family="Helvetica, Arial, sans-serif">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{w/2:.1f}" y="28" text-anchor="middle" font-size="15" font-weight="bold" fill="#0f172a">Synchronous Per-Slot Critical Path vs. 5G/6G mu=2 (250 us) Slot Deadline</text>',
    ]

    for tick in [0, 50, 100, 150, 200, 250, 300, 350, 400]:
        xx = x_us(float(tick))
        lines.append(f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{h-pad_b}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{h-pad_b+20}" text-anchor="middle" font-size="11" fill="#334155">{tick} us</text>')

    for idx, (title, segs) in enumerate(bars):
        yy = pad_t + 28 + idx * 88
        lines.append(f'<text x="{pad_l-12}" y="{yy+24}" text-anchor="end" font-size="12" font-weight="bold" fill="#0f172a">{esc(title)}</text>')
        cur = 0.0
        for _sname, val, col in segs:
            x0 = x_us(cur)
            x1 = x_us(cur + val)
            lines.append(f'<rect x="{x0:.1f}" y="{yy}" width="{max(x1-x0, 2.0):.1f}" height="38" fill="{col}"/>')
            cur += val
        lines.append(f'<text x="{x_us(cur)+8:.1f}" y="{yy+24}" font-size="11.5" font-weight="bold" fill="#0f172a">{cur:.1f} us</text>')

    # 250 us mu=2 deadline line
    dx = x_us(250.0)
    lines.append(f'<line x1="{dx:.1f}" y1="{pad_t-6}" x2="{dx:.1f}" y2="{h-pad_b}" stroke="#b91c1c" stroke-width="2.4" stroke-dasharray="6,3"/>')
    lines.append(f'<text x="{dx+6:.1f}" y="{pad_t+10}" font-size="11" font-weight="bold" fill="#b91c1c">mu=2 Deadline (250 us)</text>')

    # Legend
    leg = [
        ("Kovara Tap", "#0284c7"),
        ("Kymara FP16 PHY+RBIR", "#0f766e"),
        ("Apsidal Wasm SIMD (<1 us)", "#16a34a"),
        ("E3/jBPF IPC Wall", "#dc2626"),
        ("Oktara Prune+Tile", "#2563eb"),
    ]
    for i, (name, col) in enumerate(leg):
        lx = 60 + i * 150
        lines.append(f'<rect x="{lx}" y="{h-20}" width="12" height="12" fill="{col}"/>')
        lines.append(f'<text x="{lx+16}" y="{h-10}" font-size="10.5" fill="#1e293b">{esc(name)}</text>')

    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def render_fig3_knockout_bars(ab_rows: List[Dict[str, str]], out_path: Path) -> None:
    w, h = 860, 380
    pad_l, pad_r, pad_t, pad_b = 240, 50, 52, 48
    pw = w - pad_l - pad_r

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" font-family="Helvetica, Arial, sans-serif">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{w/2:.1f}" y="28" text-anchor="middle" font-size="15" font-weight="bold" fill="#0f172a">6-Way Leave-One-Out Knockout Ablation: NLoS Coded BLER (%) &amp; Semantic Outage (ms)</text>',
    ]

    for tick in [0, 20, 40, 60, 80, 100]:
        xx = pad_l + (tick / 100.0) * pw
        lines.append(f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{h-pad_b}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{h-pad_b+18}" text-anchor="middle" font-size="11" fill="#334155">{tick}</text>')

    row_h = (h - pad_t - pad_b) / max(len(ab_rows), 1)
    for i, r in enumerate(ab_rows):
        yy = pad_t + i * row_h + 6
        bler = min(float(r["nlos_bler_pct"]), 100.0)
        outage = min(float(r["outage_ms"]), 100.0)
        lines.append(f'<text x="{pad_l-10}" y="{yy+18:.1f}" text-anchor="end" font-size="11.5" font-weight="bold" fill="#0f172a">{esc(r["configuration"])}</text>')
        bw = max((bler / 100.0) * pw, 2.0)
        ow = max((outage / 100.0) * pw, 2.0)
        lines.append(f'<rect x="{pad_l}" y="{yy:.1f}" width="{bw:.1f}" height="13" fill="#0f766e"/>')
        lines.append(f'<text x="{pad_l+bw+6:.1f}" y="{yy+11:.1f}" font-size="10" fill="#0f766e">{float(r["nlos_bler_pct"]):.2f}% BLER</text>')
        lines.append(f'<rect x="{pad_l}" y="{yy+16:.1f}" width="{ow:.1f}" height="13" fill="#dc2626"/>')
        lines.append(f'<text x="{pad_l+ow+6:.1f}" y="{yy+27:.1f}" font-size="10" fill="#b91c1c">{float(r["outage_ms"]):.1f} ms Outage (P99 Deliv: {float(r["delivery_p99_ms"]):.2f} ms)</text>')

    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def render_fig4_dual_model_accuracy(ab_rows: List[Dict[str, str]], out_path: Path) -> None:
    w, h = 840, 360
    pad_l, pad_r, pad_t, pad_b = 240, 55, 52, 48
    pw = w - pad_l - pad_r

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" font-family="Helvetica, Arial, sans-serif">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{w/2:.1f}" y="28" text-anchor="middle" font-size="15" font-weight="bold" fill="#0f172a">Dual-Model NLoS Semantic Fidelity: Split-ResNet-18 (32 KiB) &amp; Split-ViT-Tiny (24 KiB)</text>',
    ]

    for tick in [0, 20, 40, 60, 80, 100]:
        xx = pad_l + (tick / 100.0) * pw
        lines.append(f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{h-pad_b}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{h-pad_b+18}" text-anchor="middle" font-size="11" fill="#334155">{tick}%</text>')

    row_h = (h - pad_t - pad_b) / max(len(ab_rows), 1)
    for i, r in enumerate(ab_rows):
        yy = pad_t + i * row_h + 6
        r_acc = float(r["resnet18_nlos_acc_pct"])
        v_acc = float(r["vit_tiny_nlos_acc_pct"])
        lines.append(f'<text x="{pad_l-10}" y="{yy+18:.1f}" text-anchor="end" font-size="11.5" font-weight="bold" fill="#0f172a">{esc(r["configuration"])}</text>')
        rw = (r_acc / 100.0) * pw
        vw = (v_acc / 100.0) * pw
        lines.append(f'<rect x="{pad_l}" y="{yy:.1f}" width="{rw:.1f}" height="13" fill="#1d4ed8"/>')
        lines.append(f'<text x="{pad_l+rw+6:.1f}" y="{yy+11:.1f}" font-size="10" fill="#1e3a8a">ResNet-18: {r_acc:.1f}%</text>')
        lines.append(f'<rect x="{pad_l}" y="{yy+16:.1f}" width="{vw:.1f}" height="13" fill="#0d9488"/>')
        lines.append(f'<text x="{pad_l+vw+6:.1f}" y="{yy+27:.1f}" font-size="10" fill="#115e59">ViT-Tiny: {v_acc:.1f}%</text>')

    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate TESSERON IEEE vector SVG figures from benchmark CSVs")
    parser.add_argument("--in-dir", type=Path, default=Path("/tmp/tesseron_benchmarks"))
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/tesseron_benchmarks"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ab_rows = read_csv_rows(args.in_dir / "tesseron_6way_ablation.csv")
    ts_rows = read_csv_rows(args.in_dir / "tesseron_munich_timeseries.csv")

    render_fig1_timeseries(ts_rows, args.out_dir / "fig1_munich_fresnel_semantic_cliff.svg")
    render_fig2_latency_budget(ab_rows, args.out_dir / "fig2_sub250us_stage_latency_budget.svg")
    render_fig3_knockout_bars(ab_rows, args.out_dir / "fig3_6way_knockout_ablation.svg")
    render_fig4_dual_model_accuracy(ab_rows, args.out_dir / "fig4_dual_model_semantic_fidelity.svg")
    print(f"Generated 4 IEEE vector SVG figures in {args.out_dir}")


if __name__ == "__main__":
    main()
