import numpy as np
import pandas as pd
import pytest

from aai import runner


def two_groups(a, b):
    return pd.DataFrame({"g": ["a"] * len(a) + ["b"] * len(b), "y": list(a) + list(b)})


PLAN = {"method": "compare_groups", "outcome": "y", "group": "g", "levels": ["a", "b"], "test": "auto"}


def test_real_difference_is_found_with_ci_and_effect_size():
    rng = np.random.default_rng(0)
    df = two_groups(rng.normal(10, 2, 80), rng.normal(12, 2, 80))
    result = runner.run_compare(df, PLAN)
    assert result["test"] == "welch"
    assert result["p"] < 0.001
    assert result["ci_low"] < result["difference"] < result["ci_high"]
    assert result["ci_high"] < 0  # group a is lower than b
    assert result["effect_label"] in ("medium", "large")


def test_no_difference_is_not_called_significant():
    rng = np.random.default_rng(3)
    df = two_groups(rng.normal(10, 2, 80), rng.normal(10, 2, 80))
    result = runner.run_compare(df, PLAN)
    assert result["p"] > 0.05
    assert result["ci_low"] < 0 < result["ci_high"]


def test_skewed_data_gets_mann_whitney():
    rng = np.random.default_rng(1)
    df = two_groups(rng.lognormal(1, 1.2, 100), rng.lognormal(1.3, 1.2, 100))
    assert runner.run_compare(df, PLAN)["test"] == "mannwhitney"


def test_requested_welch_is_downgraded_when_data_are_skewed():
    rng = np.random.default_rng(1)
    df = two_groups(rng.lognormal(1, 1.2, 100), rng.lognormal(1.3, 1.2, 100))
    result = runner.run_compare(df, {**PLAN, "test": "welch"})
    assert result["test"] == "mannwhitney"
    assert "not normal enough" in result["test_reason"]


def test_tiny_groups_are_refused():
    with pytest.raises(runner.AnalysisError):
        runner.run_compare(two_groups([1, 2, 3], [4, 5, 6]), PLAN)


def test_welch_matches_hand_calculation():
    a, b = [1, 2, 3, 4, 5, 6], [2, 4, 6, 8, 10, 12]
    result = runner.run_compare(two_groups(a, b), {**PLAN, "test": "welch"})
    # hand: means 3.5 and 7, variances 3.5 and 14 -> se = sqrt(3.5/6 + 14/6)
    se = np.sqrt(3.5 / 6 + 14 / 6)
    assert result["difference"] == pytest.approx(-3.5)
    assert result["statistic"] == pytest.approx(-3.5 / se)


def test_trend_finds_a_planted_slope():
    dates = pd.date_range("2025-01-01", periods=365, freq="D")
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"d": dates.strftime("%Y-%m-%d"),
                       "y": 100 + 2.0 * (dates.month - 1) + rng.normal(0, 3, 365)})
    result = runner.run_trend(df, {"method": "trend", "outcome": "y", "time": "d"})
    assert result["slope_per_month"] == pytest.approx(2.0, abs=0.5)
    assert result["ci_low"] < 2.0 < result["ci_high"]


def test_correlation_uses_spearman_when_skewed():
    rng = np.random.default_rng(0)
    x = rng.lognormal(0, 1.2, 200)
    df = pd.DataFrame({"x": x, "y": x * 2 + rng.normal(0, 1, 200)})
    result = runner.run_correlation(df, {"method": "correlation", "x": "x", "y": "y"})
    assert result["primary"] == "spearman"
    assert result["ci_low"] < result["r"] < result["ci_high"]
