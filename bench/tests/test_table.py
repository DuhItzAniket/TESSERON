import json

import numpy as np
import pytest

from bench import analysis, table
from bench.schema import ResultError

from .synthetic import make_run


def rates(k, draws=10, slots=2):
    grid = np.zeros((draws, slots), int)
    grid.flat[:k] = 1
    return grid


def rows(text):
    return [[c.strip() for c in line.strip("|").split("|")] for line in text.splitlines() if line.startswith("|")]


def test_one_row_per_point_with_every_arm():
    runs = [make_run({"ml": rates(1), "mmse": rates(4), "genie": rates(0)}, snr_db=9.0),
            make_run({"ml": rates(2), "mmse": rates(5), "genie": rates(0)}, snr_db=7.0),
            make_run({"ml": rates(3), "dft": rates(6)}, snr_db=7.0, prb=32)]
    head, _, *body = rows(table.to_markdown(runs))
    assert head[-5:] == ["Draws x slots", "ml", "mmse", "dft", "genie"]
    assert [r[-6:] for r in body] == [
        ["7", "10 x 2", "0.150", "-", "0.300", "-"],
        ["7", "10 x 2", "0.100", "0.250", "-", "0.000"],
        ["9", "10 x 2", "0.050", "0.200", "-", "0.000"],
    ]


def test_files_with_new_seeds_become_one_row():
    arms = {"ml": rates(0), "mmse": rates(2)}
    body = rows(table.to_markdown([make_run(arms, 2000), make_run(arms, 3000)]))[2:]
    assert len(body) == 1 and body[0][-3:] == ["20 x 2", "0.000", "0.100"]


def test_channel_error_table_never_shows_the_genie():
    arms = {"ml": rates(0), "mmse": rates(0), "genie": rates(0)}
    run = make_run(arms, h_err={"ml": 1.0, "mmse": 10.0, "genie": 10.0})
    text = table.to_markdown([run], channel_error=True)
    head, _, row = rows(text)
    assert "genie" not in head and row[-2:] == ["-20.0", "-10.0"]
    _, [point] = analysis.collect([run])
    assert "genie" not in point.h_err and "genie" not in point.h_ref
    assert analysis.channel_error_db(point, "genie") is None


def test_phases_do_not_mix():
    arms = {"ml": rates(0), "mmse": rates(0)}
    with pytest.raises(ResultError, match="mixed"):
        table.to_markdown([make_run(arms, 2000), make_run(arms, 100_000)])


def test_command_line(tmp_path, capsys):
    (tmp_path / "a.json").write_text(json.dumps(make_run({"ml": rates(1), "mmse": rates(2)})))
    table.main([str(tmp_path / "*.json")])
    assert "0.050 | 0.100" in capsys.readouterr().out
