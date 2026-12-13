"""KNOWN-BAD CASE: planted duplicates, a planted wrong total and a skewed column.
If the checks stop finding them, these tests fail. The good data must pass,
so we also know the checks are not simply failing everything."""
from aai import checks
from aai.profile import profile
from conftest import N_DUPLICATES, N_WRONG_TOTALS


def run(df):
    return checks.run_checks(df, profile(df), checks.load_rules())


def find(results, rule, column=None):
    return [r for r in results if r["rule"] == rule and (column is None or r["column"] == column)]


def test_planted_duplicates_are_flagged(bad_df):
    result = find(run(bad_df), "duplicate_rows")[0]
    assert result["status"] == "fail"
    assert result["rows_affected"] == N_DUPLICATES


def test_planted_wrong_totals_are_flagged(bad_df):
    result = find(run(bad_df), "column_math")[0]
    assert result["status"] == "fail"
    assert result["rows_affected"] == N_WRONG_TOTALS


def test_planted_skew_is_flagged(bad_df):
    assert find(run(bad_df), "skew", "wait_days")[0]["status"] == "fail"


def test_planted_label_variants_are_flagged(bad_df):
    result = find(run(bad_df), "label_variants", "channel")[0]
    assert result["status"] == "fail"
    assert result["rows_affected"] == 3


def test_good_data_passes_every_check(good_df):
    failed = [r for r in run(good_df) if r["status"] == "fail"]
    assert failed == [], failed


def test_rules_file_can_turn_a_check_off(bad_df, tmp_path):
    rules_file = tmp_path / "rules.json"
    rules_file.write_text('{"column_math": []}')
    rules = checks.load_rules(rules_file)
    results = checks.run_checks(bad_df, profile(bad_df), rules)
    assert find(results, "column_math") == []
