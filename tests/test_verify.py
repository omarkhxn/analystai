"""The verifier must catch a number that is wrong. Known-bad: we corrupt a result."""
import copy

import pandas as pd

from aai import clean, runner, verify
from aai.profile import profile
from conftest import make_bad

PLAN = {"method": "compare_groups", "outcome": "total", "group": "channel",
        "levels": ["online", "store"], "test": "auto"}


def prepare(tmp_path):
    raw = make_bad()
    raw_path = tmp_path / "raw.csv"
    raw.to_csv(raw_path, index=False)
    kept, _ = clean.drop_exact_duplicates(pd.read_csv(raw_path))
    clean_df, _ = clean.apply_label_map(kept, clean.build_label_map(kept, profile(kept)))
    return raw_path, pd.read_csv(raw_path), clean_df


def test_correct_result_passes_verification(tmp_path):
    raw_path, raw, clean_df = prepare(tmp_path)
    result = runner.run_plan(clean_df, PLAN)
    out = verify.verify(clean_df, PLAN, result, raw_path, raw)
    assert verify.overall(out), [c for c in out["checks"] if c["status"] == "fail"]


def test_planted_wrong_mean_is_caught(tmp_path):
    raw_path, raw, clean_df = prepare(tmp_path)
    result = runner.run_plan(clean_df, PLAN)
    broken = copy.deepcopy(result)
    broken["groups"]["online"]["mean"] += 1.0
    out = verify.verify(clean_df, PLAN, broken, raw_path, raw)
    assert not verify.overall(out)
    assert any("online: mean" in c["name"] and c["status"] == "fail" for c in out["checks"])


def test_unremoved_duplicates_are_caught(tmp_path):
    """If the clean table still had the duplicates, the row count check must fail."""
    raw_path, raw, _ = prepare(tmp_path)
    plan = PLAN
    labelled, _ = clean.apply_label_map(raw, clean.build_label_map(raw, profile(raw)))
    result = runner.run_plan(labelled, plan)
    out = verify.verify(labelled, plan, result, raw_path, raw)
    assert not verify.overall(out)
