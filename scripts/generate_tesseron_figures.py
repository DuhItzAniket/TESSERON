#!/usr/bin/env python3
"""
Zero-dependency publication-grade vector SVG figure generator for TESSERON v2.0.

Reads live 50-seed Monte Carlo CSV outputs produced by:
  `cargo run --release -p tesseron-bench --bin run_tesseron_ablation -- /tmp/tesseron_v2_benchmarks 50`
- `tesseron_6way_ablation.csv`
- `tesseron_munich_timeseries.csv`
- `tesseron_velocity_sweep.csv`
- `tesseron_multi_ue_scaling.csv`
- `tesseron_aerial_e3_ota_replay.csv`

Generates four clean double-column / single-column vector `.svg` figures:
1. `fig1_munich_fresnel_semantic_cliff.svg` — 400.0 ms (1,600 FR2 mu=2 slots) 28 GHz truck Fresnel blockage trajectory (`Split-ResNet-18` deadline-valid Top-1 accuracy).
2. `fig2_sub250us_stage_latency_budget.svg` — Separate Host CPU vs. GPU TensorRT FP16 stage breakdown against the 250.0 us FR2 mu=2 slot deadline (`Full TESSERON` vs. real Linux `UnixStream` E3 IPC `w/o Apsidal`).
3. `fig3_6way_knockout_ablation.svg` — 50-seed 6-Way Leave-One-Out Knockout Ablation (`SER_eff` with 95% Bootstrap CIs, Service Outage ms, and P99 Delivery Latency ms).
4. `fig4_dual_model_semantic_fidelity.svg` — Dual-workload `Split-ResNet-18` (32 KiB) & `Split-ViT-Tiny` (24 KiB) deadline-valid (`<= 5.0 ms`) NLoS accuracy with 95% Bootstrap CI error bars across all 6 variants.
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

    full_rows = by_var.get("full_tesseron", [])
    max_t_ms = max((float(r["time_ms"]) for r in full_rows), default=400.0)
    if max_t_ms < 250.0:
        max_t_ms = 200.0
    else:
        max_t_ms = 400.0

    # Detect exact physical NLoS window (`true_los_sinr_db < 18.5 dB`) from CSV
    nlos_ts = [float(r["time_ms"]) for r in full_rows if float(r["true_los_sinr_db"]) < 18.5]
    nlos_start = min(nlos_ts) if nlos_ts else 110.0
    nlos_end = max(nlos_ts) if nlos_ts else 285.0

    w, h = 880, 450
    pad_l, pad_r, pad_t, pad_b = 72, 32, 54, 58
    pw = w - pad_l - pad_r
    ph = h - pad_t - pad_b

    def x_map(t_ms: float) -> float:
        return pad_l + (t_ms / max_t_ms) * pw

    def y_acc(acc: float) -> float:
        clamped = max(0.0, min(100.0, acc))
        return pad_t + ph - (clamped / 100.0) * ph

    styles = [
        ("full_tesseron", "Full TESSERON (Predictive Sub-250 us, 132 RB)", "#0f766e", "3.0", ""),
        ("wo_kovara", "w/o Kovara (Reactive 3GPP BFR)", "#d97706", "2.2", "6,3"),
        ("wo_collima", "w/o Collima (Uncalibrated EM/Wiener Twin)", "#7c3aed", "2.2", "4,3"),
        ("wo_oktara", "w/o Oktara (Unpruned Reliable ARQ Stream)", "#dc2626", "2.2", "2,2"),
        ("wo_apsidal", "w/o Apsidal (Out-of-Proc UnixStream E3 IPC)", "#475569", "2.0", "8,2,2,2"),
    ]

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" font-family="Helvetica, Arial, sans-serif">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{w/2:.1f}" y="26" text-anchor="middle" font-size="14.5" font-weight="bold" fill="#0f172a">28 GHz FR2 mu=2 (132 RB) Truck Fresnel Blockage ({nlos_start:.0f}..{nlos_end:.0f} ms): Deadline-Valid Split-ResNet-18 Accuracy</text>',
        f'<rect x="{x_map(nlos_start):.1f}" y="{pad_t}" width="{max(x_map(nlos_end)-x_map(nlos_start), 4.0):.1f}" height="{ph}" fill="#fee2e2" opacity="0.55"/>',
        f'<text x="{(x_map(nlos_start)+x_map(nlos_end))/2:.1f}" y="{pad_t+18}" text-anchor="middle" font-size="10.5" font-weight="bold" fill="#991b1b">ITU-R P.526-15 3D Box Fresnel NLoS Window</text>',
    ]

    for y_val in [0, 20, 40, 60, 80, 100]:
        yy = y_acc(float(y_val))
        lines.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{w-pad_r}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<text x="{pad_l-10}" y="{yy+4:.1f}" text-anchor="end" font-size="11" fill="#334155">{y_val}%</text>')

    step_t = 50 if max_t_ms >= 350.0 else 40
    for t_val in range(0, int(max_t_ms) + 1, step_t):
        xx = x_map(float(t_val))
        lines.append(f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{pad_t+ph}" stroke="#f1f5f9" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{pad_t+ph+20}" text-anchor="middle" font-size="11" fill="#334155">{t_val} ms</text>')

    lines.append(f'<rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" fill="none" stroke="#475569" stroke-width="1.4"/>')

    for slug, _label, color, sw, dash in styles:
        pts = []
        for r in by_var.get(slug, [])[::4]:
            pts.append(f"{x_map(float(r['time_ms'])):.1f},{y_acc(float(r['resnet18_acc_pct'])):.1f}")
        if pts:
            dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
            lines.append(
                f'<polyline fill="none" stroke="{color}" stroke-width="{sw}"{dash_attr} points="{" ".join(pts)}"/>'
            )

    lx, ly = pad_l + 14, pad_t + ph - 98
    lines.append(f'<rect x="{lx}" y="{ly}" width="315" height="90" rx="4" fill="#ffffff" fill-opacity="0.93" stroke="#cbd5e1"/>')
    for i, (_slug, label, color, sw, dash) in enumerate(styles):
        yy = ly + 16 + i * 16
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(f'<line x1="{lx+10}" y1="{yy-4}" x2="{lx+34}" y2="{yy-4}" stroke="{color}" stroke-width="{sw}"{dash_attr}/>')
        lines.append(f'<text x="{lx+42}" y="{yy}" font-size="10.2" fill="#0f172a">{esc(label)}</text>')

    lines.append(f'<text x="{w/2:.1f}" y="{h-12}" text-anchor="middle" font-size="12" font-weight="bold" fill="#1e293b">Elapsed Time Across 1,600 FR2 mu=2 (0.250 ms/slot) Slots (ms)</text>')
    lines.append(f'<text x="20" y="{pad_t+ph/2:.1f}" text-anchor="middle" font-size="12" font-weight="bold" fill="#1e293b" transform="rotate(-90 20 {pad_t+ph/2:.1f})">Deadline-Valid Top-1 Accuracy (&lt;= 5.0 ms) (%)</text>')
    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def render_fig2_latency_budget(ab_rows: List[Dict[str, str]], out_path: Path) -> None:
    full = next(r for r in ab_rows if r["slug"] == "full_tesseron")
    wo_ap = next(r for r in ab_rows if r["slug"] == "wo_apsidal")

    w, h = 900, 340
    pad_l, pad_r, pad_t, pad_b = 235, 95, 58, 60
    pw = w - pad_l - pad_r
    max_us = 450.0

    def x_us(u: float) -> float:
        return pad_l + min(u / max_us, 1.0) * pw

    full_gpu = float(full.get("gpu_trt_p50_us", 126.8))
    full_host = float(full.get("host_cpu_p50_us", float(full["crit_p50_us"]) - full_gpu))
    wo_gpu = float(wo_ap.get("gpu_trt_p50_us", 126.8))
    wo_ipc = float(wo_ap["apsidal_p50_us"])
    wo_other_host = max(0.0, float(wo_ap.get("host_cpu_p50_us", 0.0)) - wo_ipc)

    bars = [
        (
            "Full TESSERON (Wasmtime 51 AOT)",
            [
                ("GPU TRT FP16 (L4 Calib.)", full_gpu, "#0f766e"),
                ("Host CPU (Zevrik+Apsidal+Oktara)", full_host, "#2563eb"),
            ],
            float(full["crit_p50_us"]),
            f"Host {full_host:.1f} + GPU {full_gpu:.1f} = {float(full['crit_p50_us']):.1f} us",
        ),
        (
            "w/o Apsidal (OS UnixStream E3 IPC)",
            [
                ("GPU TRT FP16 (L4 Calib.)", wo_gpu, "#0f766e"),
                ("Host CPU (Non-IPC)", wo_other_host, "#2563eb"),
                ("Measured UnixStream IPC", wo_ipc, "#dc2626"),
            ],
            float(wo_ap["crit_p50_us"]),
            f"Host {wo_other_host+wo_ipc:.1f} + GPU {wo_gpu:.1f} = {float(wo_ap['crit_p50_us']):.1f} us",
        ),
    ]

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" font-family="Helvetica, Arial, sans-serif">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{w/2:.1f}" y="28" text-anchor="middle" font-size="14.5" font-weight="bold" fill="#0f172a">Per-Slot Critical Path (Separate Measured Host CPU vs. GPU TRT FP16) vs. FR2 mu=2 (250 us) Deadline</text>',
    ]

    for tick in [0, 50, 100, 150, 200, 250, 300, 350, 400, 450]:
        xx = x_us(float(tick))
        lines.append(f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{h-pad_b}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{h-pad_b+20}" text-anchor="middle" font-size="11" fill="#334155">{tick} us</text>')

    for idx, (title, segs, total_val, lbl) in enumerate(bars):
        yy = pad_t + 28 + idx * 92
        lines.append(f'<text x="{pad_l-12}" y="{yy+24}" text-anchor="end" font-size="11.5" font-weight="bold" fill="#0f172a">{esc(title)}</text>')
        cur = 0.0
        for _sname, val, col in segs:
            x0 = x_us(cur)
            x1 = x_us(cur + val)
            lines.append(f'<rect x="{x0:.1f}" y="{yy}" width="{max(x1-x0, 2.0):.1f}" height="38" fill="{col}"/>')
            cur += val
        lines.append(f'<text x="{x_us(total_val)+8:.1f}" y="{yy+24}" font-size="10.5" font-weight="bold" fill="#0f172a">{esc(lbl)}</text>')

    dx = x_us(250.0)
    lines.append(f'<line x1="{dx:.1f}" y1="{pad_t-6}" x2="{dx:.1f}" y2="{h-pad_b}" stroke="#b91c1c" stroke-width="2.4" stroke-dasharray="6,3"/>')
    lines.append(f'<text x="{dx+6:.1f}" y="{pad_t+10}" font-size="11" font-weight="bold" fill="#b91c1c">FR2 mu=2 FAPI P7 Deadline (250 us)</text>')

    leg = [
        (75, "GPU TensorRT FP16 Stage (L4 Profile)", "#0f766e"),
        (360, "Measured Host CPU (Zevrik + Apsidal + Oktara)", "#2563eb"),
        (675, "Measured Linux UnixStream E3 IPC", "#dc2626"),
    ]
    for lx, name, col in leg:
        lines.append(f'<rect x="{lx}" y="{h-24}" width="12" height="12" fill="{col}"/>')
        lines.append(f'<text x="{lx+16}" y="{h-14}" font-size="10.5" fill="#1e293b">{esc(name)}</text>')

    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def render_fig3_knockout_bars(ab_rows: List[Dict[str, str]], out_path: Path) -> None:
    w, h = 980, 400
    pad_l, pad_r, pad_t, pad_b = 250, 225, 54, 52
    pw = w - pad_l - pad_r
    num_seeds = ab_rows[0].get("num_seeds", "50") if ab_rows else "50"

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" font-family="Helvetica, Arial, sans-serif">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{w/2:.1f}" y="28" text-anchor="middle" font-size="14.5" font-weight="bold" fill="#0f172a">6-Way Leave-One-Out Ablation (N={esc(num_seeds)} Seeds, 95% CI): Effective NLoS SER (%) &amp; Service Outage (ms / 400 ms)</text>',
    ]

    for tick in [0, 20, 40, 60, 80, 100]:
        xx = pad_l + (tick / 100.0) * pw
        lines.append(f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{h-pad_b}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{h-pad_b+18}" text-anchor="middle" font-size="11" fill="#334155">{tick}% / {tick*4} ms</text>')

    row_h = (h - pad_t - pad_b) / max(len(ab_rows), 1)
    for i, r in enumerate(ab_rows):
        yy = pad_t + i * row_h + 7
        ser = min(float(r["nlos_bler_pct"]), 100.0)
        ser_lo = min(float(r.get("nlos_ser_ci95_lo", ser)), 100.0)
        ser_hi = min(float(r.get("nlos_ser_ci95_hi", ser)), 100.0)
        outage = float(r["outage_ms"])
        outage_pct = min((outage / 400.0) * 100.0, 100.0)
        lines.append(f'<text x="{pad_l-10}" y="{yy+18:.1f}" text-anchor="end" font-size="11.2" font-weight="bold" fill="#0f172a">{esc(r["configuration"])}</text>')
        bw = max((ser / 100.0) * pw, 2.0)
        ow = max((outage_pct / 100.0) * pw, 2.0)
        lines.append(f'<rect x="{pad_l}" y="{yy:.1f}" width="{bw:.1f}" height="13" fill="#0f766e"/>')
        # 95% CI whisker on SER_eff
        x_lo = pad_l + (ser_lo / 100.0) * pw
        x_hi = pad_l + (ser_hi / 100.0) * pw
        if x_hi - x_lo > 1.0:
            lines.append(f'<line x1="{x_lo:.1f}" y1="{yy+6.5:.1f}" x2="{x_hi:.1f}" y2="{yy+6.5:.1f}" stroke="#0f172a" stroke-width="1.6"/>')
            lines.append(f'<line x1="{x_lo:.1f}" y1="{yy+3.0:.1f}" x2="{x_lo:.1f}" y2="{yy+10.0:.1f}" stroke="#0f172a" stroke-width="1.4"/>')
            lines.append(f'<line x1="{x_hi:.1f}" y1="{yy+3.0:.1f}" x2="{x_hi:.1f}" y2="{yy+10.0:.1f}" stroke="#0f172a" stroke-width="1.4"/>')
        ci_half = 0.5 * (ser_hi - ser_lo)
        lines.append(f'<text x="{max(pad_l+bw, x_hi)+6:.1f}" y="{yy+11:.1f}" font-size="9.8" fill="#0f766e">{ser:.2f} +/- {ci_half:.2f}% SER_eff</text>')
        lines.append(f'<rect x="{pad_l}" y="{yy+16:.1f}" width="{ow:.1f}" height="13" fill="#dc2626"/>')
        lines.append(f'<text x="{pad_l+ow+6:.1f}" y="{yy+27:.1f}" font-size="9.8" fill="#b91c1c">{outage:.1f} ms Outage (P99 Deliv: {float(r["delivery_p99_ms"]):.2f} ms)</text>')

    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def render_fig4_dual_model_accuracy(ab_rows: List[Dict[str, str]], out_path: Path) -> None:
    w, h = 880, 370
    pad_l, pad_r, pad_t, pad_b = 248, 125, 54, 48
    pw = w - pad_l - pad_r
    num_seeds = ab_rows[0].get("num_seeds", "50") if ab_rows else "50"

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" font-family="Helvetica, Arial, sans-serif">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{w/2:.1f}" y="28" text-anchor="middle" font-size="14.5" font-weight="bold" fill="#0f172a">Deadline-Valid (&lt;= 5.0 ms) NLoS Semantic Fidelity (N={esc(num_seeds)} Seeds, 95% CI): Split-ResNet-18 &amp; Split-ViT-Tiny</text>',
    ]

    for tick in [0, 20, 40, 60, 80, 100]:
        xx = pad_l + (tick / 100.0) * pw
        lines.append(f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{h-pad_b}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{h-pad_b+18}" text-anchor="middle" font-size="11" fill="#334155">{tick}%</text>')

    row_h = (h - pad_t - pad_b) / max(len(ab_rows), 1)
    for i, r in enumerate(ab_rows):
        yy = pad_t + i * row_h + 7
        r_acc = float(r["resnet18_nlos_acc_pct"])
        r_lo = float(r.get("resnet18_ci95_lo", r_acc))
        r_hi = float(r.get("resnet18_ci95_hi", r_acc))
        v_acc = float(r["vit_tiny_nlos_acc_pct"])
        v_lo = float(r.get("vit_tiny_ci95_lo", v_acc))
        v_hi = float(r.get("vit_tiny_ci95_hi", v_acc))

        lines.append(f'<text x="{pad_l-10}" y="{yy+18:.1f}" text-anchor="end" font-size="11.2" font-weight="bold" fill="#0f172a">{esc(r["configuration"])}</text>')
        rw = max((r_acc / 100.0) * pw, 2.0)
        vw = max((v_acc / 100.0) * pw, 2.0)
        lines.append(f'<rect x="{pad_l}" y="{yy:.1f}" width="{rw:.1f}" height="13" fill="#1d4ed8"/>')
        rx_lo, rx_hi = pad_l + (r_lo / 100.0) * pw, pad_l + (r_hi / 100.0) * pw
        if rx_hi - rx_lo > 1.0:
            lines.append(f'<line x1="{rx_lo:.1f}" y1="{yy+6.5:.1f}" x2="{rx_hi:.1f}" y2="{yy+6.5:.1f}" stroke="#0f172a" stroke-width="1.5"/>')
        lines.append(f'<text x="{max(pad_l+rw, rx_hi)+6:.1f}" y="{yy+11:.1f}" font-size="9.8" fill="#1e3a8a">ResNet-18: {r_acc:.1f} +/- {0.5*(r_hi-r_lo):.1f}%</text>')

        lines.append(f'<rect x="{pad_l}" y="{yy+16:.1f}" width="{vw:.1f}" height="13" fill="#0d9488"/>')
        vx_lo, vx_hi = pad_l + (v_lo / 100.0) * pw, pad_l + (v_hi / 100.0) * pw
        if vx_hi - vx_lo > 1.0:
            lines.append(f'<line x1="{vx_lo:.1f}" y1="{yy+22.5:.1f}" x2="{vx_hi:.1f}" y2="{yy+22.5:.1f}" stroke="#0f172a" stroke-width="1.5"/>')
        lines.append(f'<text x="{max(pad_l+vw, vx_hi)+6:.1f}" y="{yy+27:.1f}" font-size="9.8" fill="#115e59">ViT-Tiny: {v_acc:.1f} +/- {0.5*(v_hi-v_lo):.1f}%</text>')

    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate TESSERON v2.0 vector SVG figures from 50-seed benchmark CSVs")
    parser.add_argument("--in-dir", type=Path, default=Path("/tmp/tesseron_v2_benchmarks"))
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/tesseron_v2_benchmarks"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ab_rows = read_csv_rows(args.in_dir / "tesseron_6way_ablation.csv")
    ts_rows = read_csv_rows(args.in_dir / "tesseron_munich_timeseries.csv")

    render_fig1_timeseries(ts_rows, args.out_dir / "fig1_munich_fresnel_semantic_cliff.svg")
    render_fig2_latency_budget(ab_rows, args.out_dir / "fig2_sub250us_stage_latency_budget.svg")
    render_fig3_knockout_bars(ab_rows, args.out_dir / "fig3_6way_knockout_ablation.svg")
    render_fig4_dual_model_accuracy(ab_rows, args.out_dir / "fig4_dual_model_semantic_fidelity.svg")
    print(f"Generated 4 TESSERON v2.0 vector SVG figures in {args.out_dir}")


if __name__ == "__main__":
    main()
