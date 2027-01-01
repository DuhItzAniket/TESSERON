"""Does a 5% test reject a true null about 5% of the time?

Draws are clustered, discrete and correlated between arms, like real runs.
"""

import numpy as np
import pytest

from bench.analysis import Settings, analyse, bootstrap_means, holm, p_values

from .synthetic import errors, make_run

TRIALS, RESAMPLES = 2_000, 1_999


def rejection_rate(hypothesis, d, margin, alpha=0.05):
    rng = np.random.default_rng(99)
    return np.mean([p_values(x, bootstrap_means(x, RESAMPLES, rng), margin)[hypothesis] <= alpha for x in d])


@pytest.mark.parametrize("draws", [30, 60, 200])
@pytest.mark.parametrize("hypothesis", ["help", "harm"])
def test_null_false_positive_rate(draws, hypothesis):
    """Identical arms, margin practically zero: the rate must match alpha, not only stay below it."""
    a, b = errors(np.random.default_rng(draws), (TRIALS, draws, 4))
    rate = rejection_rate(hypothesis, (b - a).mean(-1), margin=1e-9)
    assert 0.03 <= rate <= 0.07


@pytest.mark.parametrize("hypothesis", ["help", "tie"])
def test_rate_when_the_true_gain_sits_on_the_margin(hypothesis):
    """Hardest case for both claims: the true difference equals the margin."""
    a, b = errors(np.random.default_rng(5), (200_000, 4), shift=0.3)
    margin = (b - a).mean()
    a, b = errors(np.random.default_rng(6), (TRIALS, 100, 4), shift=0.3)
    assert 0.03 <= rejection_rate(hypothesis, (b - a).mean(-1), margin) <= 0.07


def test_rare_errors_do_not_create_false_ties():
    """A rare loss of exactly the margin is often never seen. That must not be called a tie."""
    margin, draws = 0.02, 60
    d = -(np.random.default_rng(7).random((TRIALS, draws)) < margin).astype(float)
    assert np.mean((d == 0).all(1)) > 0.25
    assert rejection_rate("tie", d, margin) <= 0.05


def test_uncorrected_slots_would_be_wrong():
    """Why the draw is the unit: treating slots as independent rejects a true null far too often."""
    rng = np.random.default_rng(8)
    gap = rng.normal(0, 1, (TRIALS, 40, 1)) + rng.normal(0, 0.3, (TRIALS, 40, 10))
    d = (gap > 1).astype(float) - (gap < -1)
    by_slot = rejection_rate("help", d.reshape(TRIALS, -1), 1e-9)
    by_draw = rejection_rate("help", d.mean(-1), 1e-9)
    assert by_slot > 0.15 and 0.03 <= by_draw <= 0.07


def test_family_wise_error_over_many_null_points():
    """Twenty null points: uncorrected testing almost always finds 'something', Holm rarely does."""
    rng = np.random.default_rng(9)
    any_raw = any_holm = 0
    trials = 200
    for _ in range(trials):
        a, b = errors(rng, (20, 80, 4))
        p = []
        for d in (b - a).mean(-1):
            both = p_values(d, bootstrap_means(d, 3_999, rng), 1e-9)
            p += [both["help"], both["harm"]]
        any_raw += min(p) <= 0.05
        any_holm += min(holm(p)) <= 0.05
    assert any_raw / trials > 0.6
    assert any_holm / trials <= 0.10  # target 0.05; this leaves room for 200 trials


def test_full_pipeline_on_null_points_claims_neither_help_nor_harm():
    rng = np.random.default_rng(10)
    runs = []
    for snr in range(12):
        a, b = errors(rng, (150, 4))
        runs.append(make_run({"ml": a, "mmse": b, "genie": np.zeros((150, 4), int)}, snr_db=float(snr)))
    report = analyse(runs, "ml", ["mmse"], Settings(margin=0.02, genie_max_bler=0.1, resamples=50_000))
    assert {c["verdict"] for c in report["comparisons"]} <= {"tie", "inconclusive"}
