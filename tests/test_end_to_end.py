import json
from types import SimpleNamespace

import analystai
from aai import ask
from aai.runlog import read_log

QUESTION = "Do online orders have a different order total than store orders?"


def run_sample(sample_csv, tmp_path, question=QUESTION):
    out = tmp_path / "run"
    assert analystai.main([str(sample_csv), "--question", question, "--out", str(out)]) == 0
    return out


def test_sample_run_makes_every_output(sample_csv, tmp_path):
    out = run_sample(sample_csv, tmp_path)
    names = {p.name for p in out.iterdir()}
    assert {"report.md", "checks.json", "log.jsonl", "chart_spread.png", "chart_result.png",
            "clean_data.csv", "cleaning_changes.csv", "removed_rows.csv"} <= names


def test_sample_run_flags_every_planted_problem(sample_csv, tmp_path):
    checks = json.loads((run_sample(sample_csv, tmp_path) / "checks.json").read_text())
    failed = {(c["rule"], c["column"]) for c in checks["data_quality"] if c["status"] == "fail"}
    assert ("duplicate_rows", "(all columns)") in failed
    assert ("column_math", "total = quantity * unit_price") in failed
    assert ("skew", "delivery_days") in failed
    assert ("label_variants", "channel") in failed
    assert ("missing_values", "customer_rating") in failed
    dup = next(c for c in checks["data_quality"] if c["rule"] == "duplicate_rows")
    assert dup["rows_affected"] == 12            # planted by examples/make_sample.py
    assert all(v["status"] == "pass" for v in checks["verification"]["checks"])


def test_log_has_sequential_ids_and_no_raw_rows(sample_csv, tmp_path):
    out = run_sample(sample_csv, tmp_path)
    entries = read_log(out / "log.jsonl")
    assert [e["id"] for e in entries] == list(range(1, len(entries) + 1))
    assert {"load", "data_quality_checks", "clean_drop_duplicates", "plan", "analysis", "verify"} <= {
        e["step"] for e in entries}
    text = (out / "log.jsonl").read_text()
    assert str(sample_csv.parent) not in text     # no local folder paths in the log


def test_report_has_no_em_dashes(sample_csv, tmp_path):
    assert "\u2014" not in (run_sample(sample_csv, tmp_path) / "report.md").read_text()


def test_works_with_excel_input(sample_csv, tmp_path):
    import pandas as pd
    xlsx = tmp_path / "sample.xlsx"
    pd.read_csv(sample_csv).to_excel(xlsx, index=False)
    out = tmp_path / "run_x"
    assert analystai.main([str(xlsx), "--question", QUESTION, "--out", str(out)]) == 0
    assert (out / "report.md").exists()


def test_ask_without_key_cites_the_log(sample_csv, tmp_path):
    out = run_sample(sample_csv, tmp_path)
    result = ask.answer(out, "why did you drop those rows?")
    drop_id = next(e["id"] for e in read_log(out / "log.jsonl") if e["step"] == "clean_drop_duplicates")
    assert drop_id in result["cited"]
    assert "exact copies" in result["answer"]
    assert result["mode"].startswith("keyword")


def test_ask_says_when_the_log_has_no_answer(sample_csv, tmp_path):
    out = run_sample(sample_csv, tmp_path)
    assert "could not find" in ask.answer(out, "what is the capital of France?")["answer"]


def test_ask_is_recorded_in_the_log(sample_csv, tmp_path):
    out = run_sample(sample_csv, tmp_path)
    ask.answer(out, "which test did you use?")
    assert read_log(out / "log.jsonl")[-1]["step"] == "ask"


def test_ask_with_ai_sends_only_the_log(sample_csv, tmp_path):
    out = run_sample(sample_csv, tmp_path)
    created = []
    def create(**kw):
        created.append(kw)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text="They were copies [#4].")])
    client = SimpleNamespace(messages=SimpleNamespace(create=create))
    result = ask.answer(out, "why did you drop rows?", client=client)
    assert result["cited"] == [4] and result["mode"].startswith("Claude")
    sent = json.dumps(created[0])
    assert "ONLY the log" in sent
    assert "1001,2025" not in sent     # no raw CSV rows in the payload


def test_unanswerable_question_still_produces_a_report(sample_csv, tmp_path):
    out = run_sample(sample_csv, tmp_path, question="Why is the sky blue?")
    assert "could not run an analysis" in (out / "report.md").read_text()
