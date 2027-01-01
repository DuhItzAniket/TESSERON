"""Run the paired harness inside Aerial LLS and store the result with its provenance.

  python -m bench.run --lls-dir ~/acar/simulators/lls --python ~/venv/bin/python \
      --phase exploration --out results/ds300.json -- \
      --case 7914 --mcs 19 --prb 100 --offsets=6,7.5 --arms mmse,dft,ml,genie --seeds 60 --seed0 2000

Everything after `--` goes to the harness unchanged. The wrapper refuses to overwrite a
result, to mix exploration and confirmation seeds, and to run a confirmation from
uncommitted code or without full provenance. Checks that fail are reported and stored
under `provenance.problems`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from . import CONFIRMATION_SEED_START, schema

REPO = Path(__file__).resolve().parent.parent
HARNESS = Path(__file__).resolve().parent / "harness" / "paired_chest.py"


def harness_sha256(path: Path = HARNESS) -> str:
    """Hash with LF line endings, so Windows and Linux checkouts agree."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


class ProbeError(RuntimeError):
    """A provenance command could not run or failed. The message says why."""


def _output(*cmd, cwd=None) -> str:
    """Standard output of a command, or ProbeError with the system's or the command's own reason."""
    try:
        # No stdin: these commands must never prompt. It also avoids inheriting a stdin handle
        # that is already closed, which on Windows stops the command from starting (WinError 6).
        done = subprocess.run(
            [str(c) for c in cmd], cwd=cwd, stdin=subprocess.DEVNULL, capture_output=True,
            encoding="utf-8", errors="replace", timeout=120,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ProbeError(f"{cmd[0]} could not run: {exc}") from exc
    if done.returncode != 0:
        raise ProbeError(f"{cmd[0]} exited with {done.returncode}: {done.stderr.strip() or 'no message'}")
    return done.stdout.strip()


def _commit(folder: Path) -> dict:
    # Untracked files are ignored: saved results must not block the next confirmation run.
    return {
        "commit": _output("git", "rev-parse", "HEAD", cwd=folder),
        "clean": _output("git", "status", "--porcelain", "--untracked-files=no", cwd=folder) == "",
    }


_ENVIRONMENT = """
import json, platform, torch
print(json.dumps({"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
                  "gpu": torch.cuda.get_device_name(0)}))
"""


def collect_provenance(lls_dir: Path, python: str) -> tuple[dict, dict[str, str]]:
    """Return what could be recorded, and the reason for everything that could not."""
    checks = {
        "benchmark": lambda: _commit(REPO),
        "aerial": lambda: _commit(lls_dir),
        "environment": lambda: json.loads(_output(python, "-c", _ENVIRONMENT)),
        "gpu_driver": lambda: _output("nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"),
    }
    found, problems = {}, {}
    for name, check in checks.items():
        try:
            found[name] = check()
        except ProbeError as exc:
            found[name] = None
            problems[name] = str(exc).replace(str(Path.home()), "~").replace(Path.home().as_posix(), "~")
    return found, problems


def planned_phase(harness_args: list[str]) -> str:
    """Phase implied by --seed0 and --seeds. Both must be given explicitly."""
    ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    ap.add_argument("--seed0", type=int)
    ap.add_argument("--seeds", type=int)
    ap.add_argument("--out")
    known, _ = ap.parse_known_args(harness_args)
    if known.out is not None:
        raise ValueError("give --out before the `--`, not to the harness")
    if known.seed0 is None or known.seeds is None:
        raise ValueError("give --seed0 and --seeds explicitly")
    return schema.phase_of((known.seed0, known.seed0 + known.seeds - 1))


def run(lls_dir: Path, python: str, phase: str, out: Path, harness_args: list[str], harness: Path = HARNESS) -> dict:
    if out.exists():
        raise FileExistsError(f"{out} exists; results are never overwritten")
    if planned_phase(harness_args) != phase:
        raise ValueError(f"seeds do not match --phase {phase} (confirmation starts at {CONFIRMATION_SEED_START})")
    found, problems = collect_provenance(lls_dir, python)
    for name, reason in problems.items():
        print(f"warning: could not record {name}: {reason}", file=sys.stderr)
    if phase == "confirmation":
        if problems:
            details = "; ".join(f"{name}: {reason}" for name, reason in problems.items())
            raise RuntimeError(f"confirmation runs need full provenance. {details}")
        if not found["benchmark"]["clean"]:
            raise RuntimeError("confirmation runs need committed code: the benchmark checkout has changes")

    provenance = {
        "phase": phase,
        "harness_sha256": harness_sha256(harness),
        "command": ["paired_chest.py", *harness_args],
        **found,
        "problems": problems,
    }
    now = lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "raw.json"
        provenance["started"] = now()
        env = os.environ | {"PYTHONPATH": os.pathsep.join(("src", "."))}
        subprocess.run([python, str(harness), *harness_args, "--out", str(raw)], cwd=lls_dir, env=env, check=True)
        provenance["finished"] = now()
        data = json.loads(raw.read_text(encoding="utf-8"))
    data["args"]["out"] = out.name  # drop the local path
    data["provenance"] = provenance
    schema.validate(data, out.name)
    if schema.phase_of(r["seed"] for r in data["records"]) != phase:
        raise schema.ResultError("the harness used seeds from the other phase")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as fh:
        json.dump(data, fh)
    return data


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    cut = argv.index("--") if "--" in argv else len(argv)
    ap = argparse.ArgumentParser(description="Run the paired harness and record provenance")
    ap.add_argument("--lls-dir", type=Path, required=True, help="simulators/lls inside NVIDIA's Aerial source")
    ap.add_argument("--python", default=sys.executable, help="interpreter of the LLS environment")
    ap.add_argument("--phase", required=True, choices=["exploration", "confirmation"])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv[:cut])
    run(args.lls_dir.expanduser(), os.path.expanduser(args.python), args.phase, args.out, argv[cut + 1:])
    print("wrote", args.out)


if __name__ == "__main__":
    main()
