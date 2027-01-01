import numpy as np
import pytest

from bench import analysis
from bench.analysis import Settings, analyse, holm
from bench.schema import ResultError

from .synthetic import make_run

RNG = np.random.default_rng(0)
FAST = {"resamples": 20_000}


def settings(**kw):
    return Settings(**({"margin": 0.05, "genie_max_bler": 0.1} | FAST | kw))


def coin(p, draws=200, slots=4, rng=None):
    return ((rng or RNG).random((draws, slots)) < p).astype(int)


def one(runs, **kw):
    runs = runs if isinstance(runs, list) else [runs]
    report = analyse(runs, "ml", ["mmse"], settings(**kw))
    return report["comparisons"][0]


def test_holm_matches_worked_example():
    # sorted .005 .01 .03 .04 times 4 3 2 1, then made non-decreasing
    assert holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert holm([0.9, 0.8]) == pytest.approx([1.0, 1.0])


def test_help_harm_and_tie_are_recognised():
    good, bad, clean = coin(0.1), coin(0.5), coin(0.0)
    assert one(make_run({"ml": good, "mmse": bad, "genie": clean}))["verdict"] == "help"
    assert one(make_run({"ml": bad, "mmse": good, "genie": clean}))["verdict"] == "harm"
    assert one(make_run({"ml": good, "mmse": good.copy(), "genie": clean}))["verdict"] == "tie"


def test_difference_sign_and_size():
    ml, mmse = np.zeros((40, 4), int), np.zeros((40, 4), int)
    mmse[:10] = 1
    c = one(make_run({"ml": ml, "mmse": mmse, "genie": ml}))
    assert (c["bler_candidate"], c["bler_baseline"], c["difference"]) == (0.0, 0.25, 0.25)
    assert c["interval"][0] < 0.25 < c["interval"][1]


def test_small_noisy_sample_is_inconclusive_not_tie():
    c = one(make_run({"ml": coin(0.3, draws=35, slots=1), "mmse": coin(0.3, draws=35, slots=1), "genie": coin(0, 35, 1)}))
    assert c["verdict"] == "inconclusive"


def test_no_observed_errors_in_few_draws_is_not_a_tie():
    zero = np.zeros((40, 4), int)
    c = one(make_run({"ml": zero, "mmse": zero, "genie": zero}), margin=0.02)
    assert c["verdict"] == "inconclusive" and "saturated" in c["flags"]


def test_slots_of_one_draw_are_not_extra_evidence():
    ml, mmse = coin(0.3, 60, 1), coin(0.4, 60, 1)
    genie = coin(0, 60, 1)
    short = one(make_run({"ml": ml, "mmse": mmse, "genie": genie}))
    repeat = lambda x: np.repeat(x, 20, axis=1)
    long = one(make_run({"ml": repeat(ml), "mmse": repeat(mmse), "genie": repeat(genie)}))
    assert long["interval"] == pytest.approx(short["interval"])
    assert long["draws"] == 60


def test_failing_genie_overrides_the_verdict_but_keeps_the_family():
    runs = [make_run({"ml": coin(0.1), "mmse": coin(0.9), "genie": coin(0.5)}, snr_db=1.0),
            make_run({"ml": coin(0.1), "mmse": coin(0.9), "genie": coin(0.0)}, snr_db=9.0)]
    report = analyse(runs, "ml", ["mmse"], settings())
    assert [c["verdict"] for c in report["comparisons"]] == ["receiver_limited", "help"]
    assert report["comparisons"][0]["flags"] == ["genie_fails"]
    assert report["tests_in_family"] == 6


def test_missing_genie_and_few_draws_never_give_a_verdict():
    assert one(make_run({"ml": coin(0.0), "mmse": coin(0.9)}))["verdict"] == "unchecked"
    few = make_run({"ml": coin(0, 10), "mmse": coin(1.0, 10), "genie": coin(0, 10)})
    assert one(few)["verdict"] == "inconclusive"


def test_phases_never_mix_across_files():
    arms = {"ml": coin(0.1), "mmse": coin(0.1), "genie": coin(0)}
    with pytest.raises(ResultError, match="mixed"):
        analyse([make_run(arms, seed0=2000), make_run(arms, seed0=100_000)], "ml", ["mmse"], settings())


def test_confirmation_needs_one_known_harness():
    arms = {"ml": coin(0.1), "mmse": coin(0.1), "genie": coin(0)}
    tag = lambda h: {"harness_sha256": h}
    with pytest.raises(ResultError, match="harness"):
        one(make_run(arms, seed0=100_000))
    with pytest.raises(ResultError, match="harness"):
        one([make_run(arms, 100_000, provenance=tag("a")), make_run(arms, 200_000, provenance=tag("b"))])
    report = analyse([make_run(arms, 100_000, provenance=tag("a"))], "ml", ["mmse"], settings())
    assert report["phase"] == "confirmation" and report["evidence"]
    assert "Exploratory" not in analysis.to_markdown(report)


def test_new_seeds_are_pooled_and_reused_seeds_refused():
    arms = {"ml": coin(0.1, 40), "mmse": coin(0.3, 40), "genie": coin(0, 40)}
    assert one([make_run(arms, 2000), make_run(arms, 3000)])["draws"] == 80
    with pytest.raises(ResultError, match="twice"):
        one([make_run(arms, 2000), make_run(arms, 2000)])


def test_different_conditions_are_not_pooled():
    arms = {"ml": coin(0.1, 40), "mmse": coin(0.3, 40), "genie": coin(0, 40)}
    report = analyse([make_run(arms), make_run(arms, prb=32)], "ml", ["mmse"], settings())
    assert len(report["comparisons"]) == 2


def test_nmse_gain_is_paired_and_hidden_for_the_genie():
    arms = {"ml": coin(0.1), "mmse": coin(0.1), "genie": coin(0)}
    run = make_run(arms, h_err={"ml": 1.0, "mmse": 10.0})
    assert one(run)["nmse_gain_db"] == pytest.approx(10.0)
    report = analyse([run], "ml", ["genie"], settings())
    assert report["comparisons"][0]["nmse_gain_db"] is None


def test_self_reported_sinr_is_refused_as_an_outcome(tmp_path):
    with pytest.raises(ValueError, match="own channel estimate"):
        settings(outcome="post_eq_sinr_db")
    with pytest.raises(ValueError, match="only block errors"):
        settings(outcome="h_err")
    with pytest.raises(FileNotFoundError):  # the default outcome gets as far as reading files
        missing = str(tmp_path / "none.json")
        analysis.main([missing, "--baselines", "mmse", "--margin", "0.1", "--genie-max-bler", "0.1"])


def test_margins_are_mandatory_and_resolution_is_checked():
    with pytest.raises(TypeError):
        Settings()
    with pytest.raises(ValueError, match="resamples"):
        one(make_run({"ml": coin(0.1), "mmse": coin(0.1), "genie": coin(0)}), resamples=100)


def test_same_input_gives_same_output():
    run = make_run({"ml": coin(0.2), "mmse": coin(0.3), "genie": coin(0)})
    assert one(run) == one(run)


def test_command_line(tmp_path, capsys):
    import json
    for i, seed0 in enumerate((2000, 3000)):
        arms = {"ml": coin(0.1), "mmse": coin(0.5), "genie": coin(0)}
        (tmp_path / f"r{i}.json").write_text(json.dumps(make_run(arms, seed0)))
    analysis.main([str(tmp_path / "r*.json"), "--baselines", "mmse", "--margin", "0.05", "--genie-max-bler", "0.1",
                   "--resamples", "20000", "--out", str(tmp_path / "out.json")])
    printed = capsys.readouterr().out
    assert "400 x 4" in printed and "help" in printed and "Exploratory" in printed
    assert json.loads((tmp_path / "out.json").read_text())["comparisons"][0]["draws"] == 400


def test_width_rule_compares_with_the_method_picked_for_each_width():
    good, bad, clean = coin(0.1), coin(0.5), coin(0.0)
    arms = {"ml": good, "rkhs": good.copy(), "dft": bad, "genie": clean}
    narrow, wide = make_run(arms, prb=4), make_run(arms, prb=100)
    rule = analysis.WidthRule.parse("16:rkhs,dft")
    report = analyse([narrow, wide], "ml", ["chosen"], settings(), rule)
    assert {c["point"]["prb"]: c["verdict"] for c in report["comparisons"]} == {4: "tie", 100: "help"}
    assert report["tests_in_family"] == 6  # the rule adds no extra comparisons
    assert "rkhs up to 16 PRB" in analysis.to_markdown(report)
    other = analyse([narrow, wide], "ml", ["other"], settings(), rule)
    assert {c["point"]["prb"]: c["verdict"] for c in other["comparisons"]} == {4: "help", 100: "tie"}


@pytest.mark.parametrize("text", ["rkhs,dft", "16:rkhs", "16:rkhs,rkhs", "16:,dft", "x:rkhs,dft"])
def test_unclear_width_rules_are_refused(text):
    with pytest.raises(ValueError, match="width rule"):
        analysis.WidthRule.parse(text)


def test_width_rule_needs_both_methods():
    with pytest.raises(ResultError, match="missing"):
        analyse([make_run({"ml": coin(0.1), "rkhs": coin(0.1), "genie": coin(0.0)})], "ml", ["chosen"], settings(),
                analysis.WidthRule(16, "rkhs", "dft"))
