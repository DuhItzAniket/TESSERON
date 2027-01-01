"""The wrapper, with a stand-in harness. No GPU and no Aerial code is touched."""

import json
import subprocess
import sys

import pytest

from bench import run as runner

FAKE = '''
import argparse, json, os
ap = argparse.ArgumentParser()
for name in ("--seeds", "--seed0", "--slots", "--shift"):
    ap.add_argument(name, type=int, default=0)
ap.add_argument("--out")
a = ap.parse_args()
assert os.path.exists("marker"), "must run inside the LLS folder"
rec = [dict(arm=arm, snr_db=1.0, seed=s + a.shift, slot=t, tb_error=0.0, cb_errors=0.0, h_err=1.0, h_ref=1.0,
            post_eq_sinr_db=1.0)
       for arm in ("ml", "mmse") for s in range(a.seed0, a.seed0 + a.seeds) for t in range(a.slots)]
info = dict(profile="x", doppler_hz=1.0, rms_delay_ns=1.0, rx=4, layers=1, prb=4, code_blocks=1, tbs=100)
args = dict(case=1, arms="ml,mmse", seeds=a.seeds, seed0=a.seed0, slots=a.slots, precision="fp32", out=a.out)
json.dump(dict(args=args, info=info, records=rec), open(a.out, "w"))
'''


@pytest.fixture
def call(tmp_path, monkeypatch):
    lls = tmp_path / "lls"
    lls.mkdir()
    (lls / "marker").touch()
    fake = tmp_path / "fake.py"
    fake.write_text(FAKE)
    monkeypatch.setattr(runner, "_commit", lambda folder: {"commit": "abc", "clean": False})
    out = tmp_path / "results" / "r.json"

    def go(phase="exploration", args=("--seeds", "2", "--seed0", "10", "--slots", "2")):
        runner.run(lls, sys.executable, phase, out, list(args), harness=fake)
        return json.loads(out.read_text())

    return go


def test_result_carries_provenance_and_no_local_path(call, tmp_path):
    data = call()
    p = data["provenance"]
    assert p["phase"] == "exploration" and len(p["harness_sha256"]) == 64
    assert p["command"][0] == "paired_chest.py" and p["started"] <= p["finished"]
    assert data["args"]["out"] == "r.json"
    assert tmp_path.name not in json.dumps(data)


def test_never_overwrites(call):
    call()
    with pytest.raises(FileExistsError):
        call()


def test_phase_must_match_the_seeds(call):
    with pytest.raises(ValueError, match="phase"):
        call("confirmation")
    with pytest.raises(ValueError, match="mixed"):
        call(args=("--seeds", "3", "--seed0", "99999", "--slots", "1"))
    with pytest.raises(ValueError, match="explicitly"):
        call(args=("--seeds", "3"))


def test_confirmation_needs_committed_code(call):
    with pytest.raises(RuntimeError, match="clean"):
        call("confirmation", ("--seeds", "2", "--seed0", "100000", "--slots", "1"))


def test_harness_that_changes_phase_is_caught(call):
    with pytest.raises(ValueError, match="other phase"):
        call(args=("--seeds", "2", "--seed0", "10", "--slots", "1", "--shift", "100000"))


def test_saved_results_do_not_make_the_checkout_dirty(tmp_path):
    def git(*args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args], cwd=tmp_path, check=True)

    code = tmp_path / "code.py"
    code.write_text("a = 1\n")
    git("init", "-q")
    git("add", ".")
    git("commit", "-q", "-m", "x")
    (tmp_path / "result.json").write_text("{}")
    assert runner._commit(tmp_path)["clean"] is True
    code.write_text("a = 2\n")
    assert runner._commit(tmp_path)["clean"] is False


def test_harness_copy_matches_its_recorded_hash():
    version = json.loads((runner.HARNESS.parent / "VERSION.json").read_text())
    assert version["sha256_lf"] == runner.harness_sha256()
