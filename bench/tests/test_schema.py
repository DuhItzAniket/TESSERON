import copy
import json
from pathlib import Path

import numpy as np
import pytest

from bench import schema
from bench.schema import ResultError

from .synthetic import make_run

ZERO = np.zeros((3, 2), int)


@pytest.fixture
def run():
    return make_run({"ml": ZERO, "mmse": ZERO, "genie": ZERO})


def test_valid_run_passes(run):
    assert schema.validate(run) is run


def test_json_schema_agrees(run):
    jsonschema = pytest.importorskip("jsonschema")
    shape = json.loads((Path(schema.__file__).parent / "run.schema.json").read_text())
    jsonschema.validate(run, shape)
    run["records"][0]["tb_error"] = 2
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(run, shape)


def test_key_lists_match_json_schema():
    shape = json.loads((Path(schema.__file__).parent / "run.schema.json").read_text())["properties"]
    assert tuple(shape["args"]["required"]) == schema.ARGS_KEYS
    assert tuple(shape["info"]["required"]) == schema.INFO_KEYS
    assert tuple(shape["records"]["items"]["required"]) == schema.RECORD_KEYS


def test_missing_arm_record_is_refused(run):
    run["records"].pop()
    with pytest.raises(ResultError, match="not paired"):
        schema.validate(run)


def test_duplicate_is_refused(run):
    run["records"].append(copy.deepcopy(run["records"][0]))
    with pytest.raises(ResultError, match="duplicate"):
        schema.validate(run)


@pytest.mark.parametrize("value", [0.5, 2, float("nan"), None])
def test_block_error_must_be_zero_or_one(run, value):
    run["records"][0]["tb_error"] = value
    with pytest.raises(ResultError, match="tb_error"):
        schema.validate(run)


def test_seed_split():
    assert schema.phase_of([0, 99_999]) == "exploration"
    assert schema.phase_of([100_000, 100_001]) == "confirmation"
    with pytest.raises(ResultError, match="mixed"):
        schema.phase_of([99_999, 100_000])


def test_one_file_crossing_the_split_is_refused():
    with pytest.raises(ResultError, match="mixed"):
        schema.validate(make_run({"ml": ZERO, "mmse": ZERO}, seed0=99_998))
