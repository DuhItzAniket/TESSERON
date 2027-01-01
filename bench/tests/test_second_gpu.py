"""The published two-GPU comparison must follow from the published data."""

import json
from pathlib import Path

from bench import schema
from bench.analysis import Settings
from bench.compare_gpu import compare

RESULTS = Path(__file__).parents[1] / "results"


def test_published_comparison_follows_from_the_data():
    sides = [[schema.load(p) for p in sorted((RESULTS / name / "runs").glob("*.json"))]
             for name in ("confirmation_1", "second_gpu")]
    again = compare(*sides, Settings(margin=0.02, genie_max_bler=0.2))
    assert again == json.loads((RESULTS / "second_gpu/comparison.json").read_text(encoding="utf-8"))
    assert again["slots_changed"] == 8 and again["slots"] == 36000 and again["verdicts_changed"] == 1
    assert {r["arm"] for r in again["arms"] if r["slots_changed"]} == {"ml"}
