"""The published verdicts and figure of run 2 must follow from the published data."""

import json
from pathlib import Path

import pytest

from bench import figure, schema
from bench.analysis import Settings, WidthRule, analyse

ROOT = Path(__file__).parents[2]
FOLDER = ROOT / "bench/results/confirmation_2"
REPORTS = {n: json.loads((FOLDER / f"{n}.json").read_text(encoding="utf-8")) for n in ("primary", "secondary")}


@pytest.fixture(scope="module")
def runs():
    return [schema.load(p) for p in sorted((FOLDER / "runs").glob("*.json"))]


def test_the_run_is_complete_and_as_planned(runs):
    assert len(runs) == 56
    assert {r["provenance"]["benchmark"]["commit"][:7] for r in runs} == {"f8abfe0"}
    assert {c["draws"] for c in REPORTS["primary"]["comparisons"]} == {2400}


@pytest.mark.parametrize("name, candidate, baseline", [("primary", "ml", "chosen"), ("secondary", "chosen", "other")])
def test_published_verdicts_follow_from_the_data(runs, name, candidate, baseline):
    published = REPORTS[name]
    again = analyse(runs, candidate, [baseline], Settings(**published["settings"]), WidthRule.parse("16:rkhs,dft"))
    assert len(again["comparisons"]) == len(published["comparisons"]) == 7
    for new, old in zip(again["comparisons"], published["comparisons"]):
        for k in ("point", "draws", "bler_candidate", "bler_baseline", "bler_genie", "difference", "flags", "verdict"):
            assert new[k] == old[k]
        # NumPy versions can draw different resamples. That moves an interval by far less than 0.001.
        for k in ("interval", "simultaneous_interval"):
            assert new[k] == pytest.approx(old[k], abs=1e-3)


def test_figure_is_drawn_from_the_published_reports():
    drawn = figure.draw(REPORTS["primary"], REPORTS["secondary"], first="G")
    assert drawn == (ROOT / "assets/confirmation_2.svg").read_text(encoding="utf-8")
