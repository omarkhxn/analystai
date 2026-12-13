"""The whole run, step by step. Each step writes one entry to log.jsonl."""
import json
import platform
from datetime import datetime
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import scipy
import statsmodels

from . import charts, checks as checks_mod, clean, planner, report, runner, verify
from .loadfile import file_sha256, load_table
from .profile import profile
from .runlog import RunLog, to_jsonable


def default_out_folder(path):
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return Path("runs") / f"{Path(path).stem}_{stamp}"


def run_sensitivity(raw_df, label_map, plan, clean_result, removed_count):
    """Repeat the analysis with the duplicates kept. Does the answer change?"""
    if removed_count == 0:
        return {"ran": False, "why": "no duplicate rows were removed"}
    with_dups, _ = clean.apply_label_map(raw_df, label_map)
    try:
        other = runner.run_plan(with_dups, plan)
    except runner.AnalysisError as error:
        return {"ran": False, "why": str(error)}
    sig = lambda r: r["main"]["p"] < runner.ALPHA
    same_direction = np.sign(other["main"]["effect"]) == np.sign(clean_result["main"]["effect"])
    return {"ran": True,
            "effect_clean": clean_result["main"]["effect"], "p_clean": clean_result["main"]["p"],
            "effect_raw": other["main"]["effect"], "p_raw": other["main"]["p"],
            "same_conclusion": bool(same_direction and sig(other) == sig(clean_result))}


def run(path, question, out=None, rules_path=None, use_ai=True, client=None):
    """Run the full pipeline. Returns the output folder path."""
    path = Path(path)
    out = Path(out) if out else default_out_folder(path)
    log = RunLog(out)
    rules = checks_mod.load_rules(rules_path)

    # 1. load. Only the file NAME is logged (not the folder path).
    raw = load_table(path)
    sha = file_sha256(path)
    log.add("load", "Read the raw file. It is never modified. The fingerprint proves that.",
            inputs={"file": path.name, "question": question},
            outputs={"sha256": sha, "rows": len(raw), "columns": list(raw.columns),
                     "versions": {"python": platform.python_version(), "pandas": pd.__version__,
                                  "numpy": np.__version__, "scipy": scipy.__version__,
                                  "statsmodels": statsmodels.__version__, "duckdb": duckdb.__version__}})

    # 2. profile
    prof = profile(raw)
    log.add("profile_raw", "Counted rows, types, missing values, ranges, outliers (IQR) and categories.",
            outputs=prof)

    # 3. data-quality checks
    results = checks_mod.run_checks(raw, prof, rules)
    summary = checks_mod.summarise(results)
    log.add("data_quality_checks",
            f"Ran the data-quality rules: {summary['passed']} passed, {summary['failed']} failed, "
            f"{summary['skipped']} skipped. Failed: "
            + "; ".join(f"{c['rule']} on {c['column']} ({c['rows_affected']} rows)"
                        for c in results if c["status"] == "fail" and c["rows_affected"] is not None)
            + ". Checks only report. They change nothing.",
            inputs={"rules": rules}, outputs={"summary": summary, "results": results})

    # 4. cleaning: two documented, reversible fixes
    kept, removed = clean.drop_exact_duplicates(raw)
    log.add("clean_drop_duplicates",
            f"Dropped {len(removed)} rows that were exact copies of an earlier row. Copies count the same "
            "sale twice, which inflates totals and pulls averages towards those rows. The first copy is kept.",
            inputs={"rule": "keep first occurrence of each fully identical row"},
            outputs={"rows_removed": len(removed), "raw_row_numbers_removed": list(removed.index)})
    label_map = clean.build_label_map(kept, profile(kept))
    clean_df, changes = clean.apply_label_map(kept, label_map)
    log.add("clean_fix_labels",
            f"Changed {len(changes)} cells so that spellings differing only by case or spaces match "
            "(for example 'Online ' and 'online'). Otherwise one group would be counted as two.",
            inputs={"rule": "most common spelling wins; ties alphabetical"},
            outputs={"label_map": label_map, "cells_changed": len(changes)})
    clean_df.to_csv(out / "clean_data.csv", index_label="raw_row")
    pd.DataFrame(changes, columns=["raw_row", "column", "old", "new"]).to_csv(out / "cleaning_changes.csv", index=False)
    removed.to_csv(out / "removed_rows.csv", index_label="raw_row")
    log.add("write_clean_files",
            "Wrote the cleaned table, the list of changed cells and the removed rows. "
            "Together they let anyone undo the cleaning.",
            outputs={"clean_data.csv": file_sha256(out / "clean_data.csv"), "rows": len(clean_df),
                     "check": "rows in raw = rows in clean + rows removed",
                     "reconciles": len(raw) == len(clean_df) + len(removed)})

    # 5. plan
    clean_prof = profile(clean_df)
    made = planner.make_plan(question, clean_df, clean_prof, use_ai, client)
    plan = made["plan"]
    log.add("plan", f"Chose the analysis ({made['planner']} planner): {plan['method']}. "
            + ("Plans from an AI are checked against the real columns before they run. " if made["ai"] else "")
            + " ".join(made["notes"]),
            inputs={"question": question}, outputs={"plan": plan, "notes": made["notes"]}, ai=made["ai"])

    run_info = {"question": question, "file": path.name, "profile": prof, "checks": results,
                "cleaning": {"rows_removed": len(removed), "cells_relabelled": len(changes),
                             "label_examples": list(dict.fromkeys((c["old"], c["new"]) for c in changes))[:3],
                             "rows_after": len(clean_df)},
                "plan": plan, "planner": made["planner"], "plan_notes": made["notes"],
                "result": None, "charts": [], "verification": None, "sensitivity": {}}
    checks_json = {"data_quality": results, "data_quality_summary": summary,
                   "assumptions": [], "verification": None, "sensitivity": None, "plan_notes": made["notes"]}

    # 6. run + verify + sensitivity
    if plan["method"] == "unsupported":
        run_info["error"] = plan["reason"]
        log.add("analysis_skipped", "No analysis was run. " + plan["reason"], outputs={"reason": plan["reason"]})
    else:
        try:
            result = runner.run_plan(clean_df, plan)
        except runner.AnalysisError as error:
            run_info["error"] = str(error)
            log.add("analysis_skipped", f"The analysis could not run: {error}", outputs={"reason": str(error)})
            result = None
        if result:
            bad_math = [c for c in results if c["rule"] == "column_math" and c["status"] == "fail"
                        and plan.get("outcome") and plan["outcome"] in c["column"]]
            for c in bad_math:
                result["warnings"].append(f"'{plan['outcome']}' failed the check '{c['column']}' on "
                                          f"{c['rows_affected']} rows. Those rows were kept, so check the result with care.")
            run_info["result"] = result
            log.add("analysis", f"Ran {plan['method']} and recorded the estimate, confidence interval, "
                    "effect size and assumption checks. " + result.get("test_reason", ""), inputs={"plan": plan}, outputs=result)

            ver = verify.verify(clean_df, plan, result, path, raw)
            run_info["verification"] = ver
            bad = sum(c["status"] == "fail" for c in ver["checks"])
            log.add("verify", f"Recomputed the key numbers in SQL from {ver['source']}. "
                    f"{len(ver['checks']) - bad} of {len(ver['checks'])} match.", outputs=ver)

            sens = run_sensitivity(raw, label_map, plan, result, len(removed))
            run_info["sensitivity"] = sens
            log.add("sensitivity", "Repeated the analysis with the duplicate rows kept, to see whether "
                    "cleaning changes the answer.", outputs=sens)

            cols = [plan["outcome"]] if plan["method"] != "correlation" else [plan["x"], plan["y"]]
            run_info["charts"] = [charts.spread_chart(clean_df, cols, out / "chart_spread.png"),
                                  charts.result_chart(clean_df, plan, result, out / "chart_result.png")]
            checks_json.update({"assumptions": result["assumptions"], "verification": ver, "sensitivity": sens})

    # 7. outputs
    (out / "checks.json").write_text(json.dumps(to_jsonable(checks_json), indent=2), encoding="utf-8")
    (out / "report.md").write_text(report.build_report(run_info), encoding="utf-8")
    log.add("report", "Wrote report.md, checks.json and the charts.",
            outputs={"files": sorted(p.name for p in out.iterdir())})
    return out
