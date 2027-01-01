"""The published verdicts must follow from the published data."""

import json
from pathlib import Path

import pytest

from bench import figure, schema
from bench.analysis import Settings, analyse

ROOT = Path(__file__).parents[2]
FOLDER = ROOT / "bench/results/confirmation_1"


@pytest.mark.parametrize("name", ["primary", "secondary"])
def test_published_verdicts_follow_from_the_data(name):
    published = json.loads((FOLDER / f"{name}.json").read_text(encoding="utf-8"))
    runs = [schema.load(p) for p in sorted((FOLDER / "runs").glob("*.json"))]
    first = published["comparisons"]
    baselines = list(dict.fromkeys(c["baseline"] for c in first))
    again = analyse(runs, first[0]["candidate"], baselines, Settings(**published["settings"]))

    def summary(report):
        return [(c["point"], c["baseline"], c["draws"], c["difference"], c["verdict"]) for c in report["comparisons"]]

    assert summary(again) == summary(published)


def test_figure_is_drawn_from_the_published_report():
    report = json.loads((FOLDER / "primary.json").read_text(encoding="utf-8"))
    assert figure.draw(report) == (ROOT / "assets/confirmation_1.svg").read_text(encoding="utf-8")
