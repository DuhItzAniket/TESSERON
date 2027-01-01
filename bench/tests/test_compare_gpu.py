import numpy as np
import pytest

from bench.analysis import Settings
from bench.compare_gpu import compare
from bench.schema import ResultError

from .synthetic import make_run

SETTINGS = Settings(margin=0.02, genie_max_bler=0.2, resamples=20_000)
ARMS = ("mmse", "rkhs", "dft", "ml", "genie")


def grids(draws=200):
    rng = np.random.default_rng(1)
    return {a: (rng.random((draws, 2)) < (0.05 if a == "genie" else 0.2)).astype(int) for a in ARMS}


def test_identical_runs_show_no_effect():
    g = grids()
    r = compare([make_run(g)], [make_run(g)], SETTINGS)
    assert r["small_effect"] and r["slots_changed"] == 0 and r["verdicts_changed"] == 0
    assert r["slots"] == 200 * 2 * len(ARMS)


def test_changes_are_counted_and_signed():
    a, b = grids(), grids()
    clean = np.argwhere(b["ml"] == 0)[:8]
    b["ml"][tuple(clean.T)] = 1  # 8 of 400 slots now fail on the second GPU
    r = compare([make_run(a)], [make_run(b)], SETTINGS)
    ml = next(x for x in r["arms"] if x["arm"] == "ml")
    assert ml["slots_changed"] == 8 and ml["difference"] == pytest.approx(0.02)
    assert not r["small_effect"]


def test_opposite_changes_cancel_in_the_rate_but_are_still_counted():
    a, b = grids(), grids()
    b["ml"][tuple(np.argwhere(a["ml"] == 0)[:3].T)] = 1
    b["ml"][tuple(np.argwhere(a["ml"] == 1)[:3].T)] = 0
    r = compare([make_run(a)], [make_run(b)], SETTINGS)
    assert r["slots_changed"] == 6 and r["small_effect"]


@pytest.mark.parametrize("other", [{"seed0": 3000}, {"snr_db": 9.0}])
def test_different_draws_or_points_are_refused(other):
    g = grids()
    with pytest.raises(ResultError):
        compare([make_run(g)], [make_run(g, **other)], SETTINGS)
