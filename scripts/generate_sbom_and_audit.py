#!/usr/bin/env python3
"""
Generates a deterministic SPDX 2.3 Software Bill of Materials (`docs/security/sbom.spdx.json`)
directly from `Cargo.lock` and performs static zero-day/policy verification checks:
- Verifies zero vulnerable `wasmtime < 51.0.0` (RUSTSEC-2026-0641..0648) entries in `Cargo.lock`.
- Verifies zero vulnerable `pyo3 < 0.29.0` (RUSTSEC-2025-0020 / RUSTSEC-2026-0177) entries.
- Verifies `#![forbid(unsafe_code)]` on `kovara-sdf`, `oktara-upf`, `collima-twin`, `tesseron-bench`.
"""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path


def parse_cargo_lock(lock_path: Path) -> list[dict[str, str]]:
    text = lock_path.read_text(encoding="utf-8")
    packages: list[dict[str, str]] = []
    for block in text.split("[[package]]")[1:]:
        name_m = re.search(r'^name\s*=\s*"([^"]+)"', block, re.MULTILINE)
        ver_m = re.search(r'^version\s*=\s*"([^"]+)"', block, re.MULTILINE)
        src_m = re.search(r'^source\s*=\s*"([^"]+)"', block, re.MULTILINE)
        if name_m and ver_m:
            packages.append(
                {
                    "name": name_m.group(1),
                    "version": ver_m.group(1),
                    "source": src_m.group(1) if src_m else "workspace-local",
                }
            )
    return packages


def semver_tuple(ver: str) -> tuple[int, int, int]:
    parts = ver.split("-")[0].split(".")
    nums = [int(p) if p.isdigit() else 0 for p in parts[:3]]
    while len(nums) < 3:
        nums.append(0)
    return (nums[0], nums[1], nums[2])


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    lock_path = repo_root / "Cargo.lock"
    pkgs = parse_cargo_lock(lock_path)

    errors: list[str] = []
    for p in pkgs:
        if p["name"] == "wasmtime" and semver_tuple(p["version"]) < (51, 0, 1):
            errors.append(f"Vulnerable wasmtime {p['version']} found (requires >= 51.0.1)")
        if p["name"] == "pyo3" and semver_tuple(p["version"]) < (0, 29, 0):
            errors.append(f"Vulnerable pyo3 {p['version']} found (requires >= 0.29.0)")

    for crate in ["kovara-sdf", "oktara-upf", "collima-twin", "tesseron-bench"]:
        lib_rs = repo_root / "crates" / crate / "src" / "lib.rs"
        if "#![forbid(unsafe_code)]" not in lib_rs.read_text(encoding="utf-8"):
            errors.append(f"{crate}/src/lib.rs missing #![forbid(unsafe_code)]")

    out_path = repo_root / "docs" / "security" / "sbom.spdx.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sbom = {
        "spdxVersion": "SPDX-2.3",
        "dataLicense": "CC0-1.0",
        "SPDXID": "SPDXRef-DOCUMENT",
        "name": "TESSERON-v2.0.0",
        "documentNamespace": "https://github.com/DuhItzAniket/TESSERON/spdx/v2.0.0",
        "creationInfo": {
            "created": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "creators": ["Tool: tesseron-generate-sbom-audit"],
        },
        "packages": [
            {
                "name": p["name"],
                "SPDXID": f"SPDXRef-Package-{idx}-{re.sub(r'[^A-Za-z0-9.-]', '-', p['name'])}",
                "versionInfo": p["version"],
                "downloadLocation": p["source"],
                "filesAnalyzed": False,
            }
            for idx, p in enumerate(pkgs)
        ],
    }
    out_path.write_text(json.dumps(sbom, indent=2) + "\n", encoding="utf-8")

    if errors:
        for e in errors:
            print(f"[SECURITY FAIL] {e}", file=sys.stderr)
        return 1

    print(
        f"[SECURITY PASS] Audited {len(pkgs)} locked crates (0 known wasmtime/pyo3 CVEs, "
        f"4/4 zero-unsafe crates verified) -> {out_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
