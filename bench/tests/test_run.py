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
    out = tmp_path / "results" / "r.json"

    def go(phase="exploration", args=("--seeds", "2", "--seed0", "10", "--slots", "2"), clean=True, problems=None):
        found = {"benchmark": {"commit": "abc", "clean": clean}, "aerial": {"commit": "def", "clean": False},
                 "environment": {"gpu": "test"}, "gpu_driver": "1"}
        monkeypatch.setattr(runner, "collect_provenance", lambda lls_dir, python: (found, problems or {}))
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


FRESH = ("--seeds", "2", "--seed0", "100000", "--slots", "1")


def test_confirmation_runs_when_everything_is_recorded(call):
    assert call("confirmation", FRESH)["provenance"]["problems"] == {}


def test_confirmation_needs_committed_code(call):
    with pytest.raises(RuntimeError, match="has changes"):
        call("confirmation", FRESH, clean=False)


def test_failed_check_stops_confirmation_and_is_kept_for_exploration(call, capsys):
    broken = {"benchmark": "git exited with 128: detected dubious ownership"}
    with pytest.raises(RuntimeError, match="benchmark: git exited with 128: detected dubious ownership"):
        call("confirmation", FRESH, problems=broken)
    assert call(problems=broken)["provenance"]["problems"] == broken
    assert "could not record benchmark: git exited with 128" in capsys.readouterr().err


def test_command_failures_keep_their_reason(tmp_path):
    with pytest.raises(runner.ProbeError, match="exited with 3: the reason"):
        runner._output(sys.executable, "-c", "import sys; sys.stderr.write('the reason'); sys.exit(3)")
    with pytest.raises(runner.ProbeError, match="could not run"):
        runner._output("no-such-program-here")
    with pytest.raises(runner.ProbeError, match="(?i)not a git repository"):
        runner._commit(tmp_path)


def test_missing_checks_are_all_reported(tmp_path):
    found, problems = runner.collect_provenance(tmp_path, "no-such-python-here")
    assert found["aerial"] is None and "not a git repository" in problems["aerial"].lower()
    assert found["environment"] is None and "could not run" in problems["environment"]


@pytest.mark.skipif(sys.platform != "win32", reason="Windows handle behaviour")
def test_commands_start_when_the_stdin_handle_is_invalid():
    """pytest's output capture can leave such a handle; git then failed to start and looked merely 'not clean'."""
    code = (
        "import ctypes\n"
        "k = ctypes.WinDLL('kernel32'); k.SetStdHandle.argtypes = [ctypes.c_ulong, ctypes.c_void_p]\n"
        "k.SetStdHandle(-10 & 0xFFFFFFFF, 0xDEAD0)\n"
        "from bench import run\n"
        "print(run._output('git', '--version'))\n"
    )
    done = subprocess.run([sys.executable, "-c", code], cwd=runner.REPO, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60)
    assert done.returncode == 0 and "git version" in done.stdout, done.stdout


def test_harness_that_changes_phase_is_caught(call):
    with pytest.raises(ValueError, match="other phase"):
        call(args=("--seeds", "2", "--seed0", "10", "--slots", "1", "--shift", "100000"))


def test_saved_results_do_not_make_the_checkout_dirty(tmp_path):
    def git(*args):
        runner._output("git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args, cwd=tmp_path)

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
