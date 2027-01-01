"""Paired PUSCH comparison of channel estimators inside NVIDIA Aerial LLS.

Every arm decodes the same payload bits, channel realisation and noise: all three
come from seeded counter-based generators and only the channel estimator changes.
`--check-pairing` asserts that on the received samples.

Arms
  mmse   LLS selector 1 (multistage MMSE; the LLS model of cuPHY's fallback)
  ml     NVIDIA's released estimator, backend qat_spec (PyTorch, not native cuPHY)
  rkhs   LLS selector 2
  dft    LLS selector 4
  genie  true channel given to the equaliser

This runs NVIDIA's released PyTorch model. It is NOT a measurement of the native
cuPHY implementation and NOT a latency benchmark.

Run from simulators/lls:
  uv run --no-sync python /path/paired_chest.py --case 7912 --offsets=-2,0 --seeds 4
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path.cwd()))  # makes `ml.chest.airan` importable

from aerial_lls.pusch import performance as perf  # noqa: E402
from aerial_lls.pusch.catalogs.performance import PuschPerformanceCase  # noqa: E402
from aerial_lls.pusch import performance_case_spec, with_pusch_runtime_overrides  # noqa: E402
from aerial_lls.pusch.performance_config import _performance_builder  # noqa: E402
from aerial_lls.pusch.channel_estimator import PuschChannelEstimator  # noqa: E402
from aerial_lls.pusch.receiver_performance import _single_dmrs_config  # noqa: E402
from aerial_lls.runtime import ExecutionPolicy  # noqa: E402
from ml.chest.airan import EstimatorModel  # noqa: E402

# TF32 shortcuts move the FP8 model measurably on noise-like inputs; keep exact FP32 everywhere.
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

perf.active_optimization_backend = lambda: "original"

SELECTOR = {"mmse": 1, "ml": 1, "rkhs": 2, "dft": 4, "genie": 1}


class Recorder:
    """Capture per-slot outcomes, which LLS otherwise aggregates."""

    def __init__(self) -> None:
        self.rows: list[dict] = []
        self._original = perf.complete_pusch_performance_receive

    def __enter__(self):
        def wrapped(config, frontend, **kwargs):
            out = self._original(config, frontend, **kwargs)
            err, ref = out.channel_estimation_error_power, out.channel_estimation_reference_power
            self.rows.append(
                {
                    "tb_error": out.transport_block_error,
                    "cb_errors": out.code_block_errors,
                    "h_err": err,
                    "h_ref": ref,
                    "post_eq_sinr_db": out.post_eq_sinr_db.reshape(-1)[-1],
                }
            )
            return out

        perf.complete_pusch_performance_receive = wrapped
        return self

    def __exit__(self, *exc):
        perf.complete_pusch_performance_receive = self._original
        return False

    def materialise(self) -> list[dict]:
        def num(v):
            return float("nan") if v is None else float(torch.as_tensor(v).double().sum().item())

        return [{k: num(v) for k, v in row.items()} for row in self.rows]


def build_config(args, arm: str, offset: float, seed: int):
    # A mode-10 catalog row supplies "single transmission, no HARQ, genie measurements"; only its
    # fixed-reference-channel string is replaced, using LLS's own L<layers>T<table>M<mcs>B<prb> form.
    spec = performance_case_spec(args.case)
    if args.mcs is not None:
        spec = replace(spec, frc=f"L{args.layers}T{args.mcs_table}M{args.mcs}B{args.prb or 273}")
        spec = replace(spec, required_snr_db=0.0)  # offsets are then absolute SNR in dB
        config = _performance_builder().resolve(spec, frame_count=1, snr_offset_db=offset)
        config = with_pusch_runtime_overrides(config, seed=seed)
        config = replace(config, receiver=replace(config.receiver, channel_estimator=SELECTOR[arm]))
    else:
        config = PuschPerformanceCase(args.case).config(
            frame_count=1, snr_offset_db=offset, seed=seed,
            channel_estimator=SELECTOR[arm], allocation_resource_blocks=args.prb,
        )
    channel = config.channel
    changes = {}
    if args.doppler is not None:
        changes["doppler_hz"] = float(args.doppler)
    if args.delay_scale != 1.0:
        changes["path_delays_ns"] = tuple(d * args.delay_scale for d in channel.path_delays_ns)
    if changes:
        channel = replace(channel, **changes)
    receiver = replace(
        config.receiver,
        genie_channel_enabled=True,
        genie_equalizer_enabled=(arm == "genie"),
    )
    return replace(config, channel=channel, receiver=receiver)


def rms_delay_ns(channel) -> float:
    p = np.power(10.0, np.asarray(channel.path_powers_db) / 10)
    d = np.asarray(channel.path_delays_ns)
    p = p / p.sum()
    return float(math.sqrt(max((p * d**2).sum() - (p * d).sum() ** 2, 0.0)))


def run_arm(config, arm: str, policy, slots: int, model):
    plan = perf.PuschPerformancePlan(config, policy, slot_count=slots)
    original = perf.prepare_performance_channel_estimators
    if arm == "ml":

        def prepare(cfg, *, device, complex_dtype, fast=False):
            return tuple(
                PuschChannelEstimator(
                    _single_dmrs_config(cfg, symbol),
                    device=device,
                    complex_dtype=complex_dtype,
                    fast=fast,
                    ext_estimate_func=model.estimate,
                )
                for symbol in cfg.dmrs.symbols
            )

        perf.prepare_performance_channel_estimators = prepare
    try:
        with Recorder() as rec:
            plan.prepare()
            result = plan.run(None)
            rows = rec.materialise()
    finally:
        perf.prepare_performance_channel_estimators = original
    if len(rows) != slots:
        raise RuntimeError(f"{arm}: recorded {len(rows)} slots, expected {slots}")
    if sum(r["tb_error"] for r in rows) != float(result.transport_block_errors):
        raise RuntimeError(f"{arm}: recorder disagrees with LLS block-error count")
    last = result.slots[-1].raw_receive_samples if result.slots else None
    return rows, last


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", type=int, default=7912)
    ap.add_argument("--offsets", default="0")
    ap.add_argument("--arms", default="mmse,ml,genie")
    ap.add_argument("--seeds", type=int, default=4, help="independent channel draws")
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--slots", type=int, default=2, help="slots per channel draw")
    ap.add_argument("--prb", type=int, default=None)
    ap.add_argument("--doppler", type=float, default=None)
    ap.add_argument("--delay-scale", type=float, default=1.0)
    ap.add_argument("--mcs", type=int, default=None, help="custom MCS; offsets become absolute SNR")
    ap.add_argument("--mcs-table", type=int, default=0, help="LLS table index as used in its FRC strings")
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--precision", default="fp64", choices=["fp32", "fp64"])
    ap.add_argument("--check-pairing", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    arms = args.arms.split(",")
    offsets = [float(x) for x in args.offsets.split(",")]
    policy = ExecutionPolicy(
        device="cuda:0",
        fidelity="exact" if args.precision == "fp64" else "fast",
        precision=args.precision,
        noise_backend="threefry",
        optimization_backend="original",  # eager for every arm: custom estimators cannot be graph-captured
    )
    model = EstimatorModel(backend="qat_spec", device="cuda:0") if "ml" in arms else None
    warnings.simplefilter("error", RuntimeWarning)  # a silent ML->MMSE fallback must stop the run

    records, elapsed = [], {a: 0.0 for a in arms}
    info = None
    for offset in offsets:
        for seed in range(args.seed0, args.seed0 + args.seeds):
            reference = None
            for arm in arms:
                config = build_config(args, arm, offset, seed)
                if info is None:
                    c = config.channel
                    info = {
                        "profile": c.profile, "doppler_hz": c.doppler_hz,
                        "rms_delay_ns": rms_delay_ns(c), "cfo_hz": c.cfo_hz,
                        "delay_s": c.delay_seconds, "rx": c.output_antennas,
                        "layers": config.allocation.layers, "prb": config.allocation.rb_size,
                        "dmrs_symbols": list(config.dmrs.symbols),
                        "qm": getattr(config.coding, "modulation_order", None), "code_blocks": config.coding.code_blocks,
                        "tbs": config.coding.transport_block_size,
                    }
                start = time.perf_counter()
                rows, samples = run_arm(config, arm, policy, args.slots, model)
                elapsed[arm] += time.perf_counter() - start
                if args.check_pairing:
                    if samples is None:
                        raise RuntimeError("pairing check needs retained samples; use --precision fp64")
                    if reference is None:
                        reference = samples.clone()
                    elif not torch.equal(reference, samples):
                        raise RuntimeError(f"arm {arm} saw different received samples")
                for slot, row in enumerate(rows):
                    records.append({"arm": arm, "snr_db": config.channel.snr_db, "offset_db": offset,
                                    "seed": seed, "slot": slot, **row})

    used = sorted({r.used for r in model.records}) if model else []
    if model and used != ["qat_spec"]:
        raise RuntimeError(f"ML arm did not run only the released model: {used}")

    print(json.dumps(info))
    for offset in offsets:
        for arm in arms:
            sel = [r for r in records if r["arm"] == arm and r["offset_db"] == offset]
            errors = sum(r["tb_error"] for r in sel)
            ref = sum(r["h_ref"] for r in sel)
            nmse = 10 * math.log10(sum(r["h_err"] for r in sel) / ref) if ref and arm != "genie" else float("nan")
            print(f"snr {sel[0]['snr_db']:6.2f} dB  {arm:5s}  BLER {errors / len(sel):.4f} "
                  f"({int(errors)}/{len(sel)})  NMSE {nmse:7.2f} dB")
    n = args.seeds * args.slots * len(offsets)
    print("seconds per slot:", {a: round(t / n, 3) for a, t in elapsed.items()},
          "peak MiB", torch.cuda.max_memory_allocated() // 2**20)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        meta = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        args.out.write_text(json.dumps({"args": meta, "info": info, "records": records}))
        print("wrote", args.out)


if __name__ == "__main__":
    main()
