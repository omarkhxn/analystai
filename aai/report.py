"""Step 7: write report.md in plain English. Every number comes from `result`."""
from .runner import ALPHA


def num(x, digits=2):
    return f"{x:,.{digits}f}"


def pval(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def answer_lines(plan, result):
    """The short answer, 2 to 4 short sentences."""
    sig = result["p"] < ALPHA
    cut = f"The cut-off for 'significant' was set at {ALPHA} before the test."
    if plan["method"] == "compare_groups":
        a, b = plan["levels"]
        y = plan["outcome"]
        measure = "average" if result["test"] == "welch" else "median"
        diff = result["difference"]
        line = (f"The {measure} {y} is {num(abs(diff))} {'higher' if diff > 0 else 'lower'} "
                f"for {a} than for {b}." if diff != 0 else f"The {measure} {y} is the same for {a} and {b}.")
        ci = f"The 95% confidence interval for that gap is {num(result['ci_low'])} to {num(result['ci_high'])}."
        if sig:
            verdict = f"This is unlikely to be chance alone ({pval(result['p'])}). {cut}"
        else:
            verdict = (f"The data do not show a clear difference ({pval(result['p'])}). "
                       f"That does not prove there is none. The interval shows what the data could still hide. {cut}")
        return [line, ci, verdict,
                f"Effect size: {result['effect_name']} = {num(result['effect'])}, which is {result['effect_label']}."]
    if plan["method"] == "trend":
        s = result["slope_per_month"]
        line = (f"{plan['outcome']} {'rises' if s > 0 else 'falls'} by about {num(abs(s))} per month "
                f"({num(abs(result['slope_pct_of_mean']), 1)}% of its average).")
        ci = f"The 95% confidence interval for the monthly change is {num(result['ci_low'])} to {num(result['ci_high'])}."
        verdict = (f"A straight line fits with {pval(result['p'])}. {cut}" if sig else
                   f"The data do not show a clear straight-line trend ({pval(result['p'])}). {cut}")
        return [line, ci, verdict,
                f"The line explains {num(100 * result['r_squared'], 0)}% of the month-to-month movement "
                f"(R squared = {num(result['r_squared'])}, {result['effect_label']})."]
    r = result["r"]
    line = (f"{plan['x']} and {plan['y']} have a {result['effect_label']} "
            f"{'positive' if r > 0 else 'negative'} relationship ({result['primary']} r = {num(r)}).")
    ci = f"The 95% confidence interval for r is {num(result['ci_low'])} to {num(result['ci_high'])}."
    verdict = (f"This is unlikely to be chance alone ({pval(result['p'])}). {cut}" if sig else
               f"The data do not show a clear relationship ({pval(result['p'])}). {cut}")
    return [line, ci, verdict]


def table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return out


def build_report(run):
    """`run` is the dict the pipeline collects. Returns markdown text."""
    plan, result = run["plan"], run.get("result")
    L = [f"# Analysis report", "",
         f"**Question:** {run['question']}", f"**File:** {run['file']}", ""]

    L += ["## Short answer", ""]
    if result:
        L += [f"- {line}" for line in answer_lines(plan, result)]
    else:
        L += [f"- I could not run an analysis. {run['error']}",
              "- The data checks below still ran. Reword the question to name the columns."]
    for w in (result or {}).get("warnings", []):
        L.append(f"- Warning: {w}")
    L.append("")

    prof, checks = run["profile"], run["checks"]
    failed = [c for c in checks if c["status"] == "fail"]
    L += ["## The data", "",
          f"The file has {prof['rows']} rows and {prof['n_columns']} columns. "
          f"{len(failed)} of {sum(c['status'] != 'skipped' for c in checks)} data-quality checks failed.", ""]
    if failed:
        L += table(["Check", "Column", "Rows affected", "What it means"],
                   [(c["rule"], c["column"], "n/a" if c["rows_affected"] is None else c["rows_affected"],
                     c["detail"]) for c in failed])
        L.append("")

    cl = run["cleaning"]
    L += ["## What I changed", "",
          "Only two fixes are applied. Both can be undone. The raw file is untouched.", "",
          f"- Dropped {cl['rows_removed']} rows that were exact copies of an earlier row "
          "(listed in `removed_rows.csv`).",
          f"- Changed {cl['cells_relabelled']} cells so spellings match, e.g. "
          + (", ".join(f"'{o}' to '{n}'" for o, n in cl["label_examples"]) or "no examples")
          + " (listed in `cleaning_changes.csv`).",
          f"- Rows used in the analysis: {cl['rows_after']}.", ""]
    still = [c for c in failed if c["rule"] not in ("duplicate_rows", "duplicate_key", "label_variants")]
    if still:
        L += ["**Flagged but NOT changed.** A person who knows the business must decide:", ""]
        L += [f"- {c['rule']} on {c['column']}: {c['detail']}" for c in still]
        L.append("")

    L += ["## How the analysis was chosen", "",
          f"- Planner: {run['planner']}. {plan.get('rationale', '')}"]
    L += [f"- Note: {n}" for n in run["plan_notes"]]
    if result and plan["method"] == "compare_groups":
        L.append(f"- Test used: {result['test']}. {result['test_reason']}")
    L.append("")

    if result:
        L += ["## Numbers", ""]
        if plan["method"] == "compare_groups":
            L += table(["Group", "n", "mean", "median", "sd", "skew"],
                       [(k, v["n"], num(v["mean"]), num(v["median"]), num(v["sd"]), num(v["skew"]))
                        for k, v in result["groups"].items()])
        elif plan["method"] == "trend":
            L += table(["Month", "rows", "mean"],
                       [(k, v["count"], num(v["mean"])) for k, v in result["monthly"].items()])
        else:
            L += table(["Measure", "r", "p"],
                       [("Pearson", num(result["pearson_r"]), pval(result["pearson_p"])),
                        ("Spearman (ranks)", num(result["spearman_r"]), pval(result["spearman_p"]))])
        L.append("")

        L += ["## Are the test's assumptions met?", ""]
        L += table(["Assumption", "Met?", "Detail"],
                   [(a["name"], "yes" if a["ok"] else "NO", a["detail"]) for a in result["assumptions"]])
        L.append("")

        ver = run["verification"]
        bad = [c for c in ver["checks"] if c["status"] == "fail"]
        L += ["## Was it checked a second way?", "",
              f"The key numbers were recomputed in SQL from {ver['source']}. "
              f"{len(ver['checks']) - len(bad)} of {len(ver['checks'])} match.",
              ("All match." if not bad else "MISMATCH. Do not trust the result until this is explained:")]
        L += [f"- {c['name']}: pandas {c['pandas']:.6g}, SQL {c['sql']:.6g}" for c in bad]
        L.append("")

        sens = run["sensitivity"]
        L += ["## Does cleaning change the answer?", ""]
        if sens.get("ran"):
            L += [f"With the duplicate rows kept, the effect is {num(sens['effect_raw'], 3)} "
                  f"({pval(sens['p_raw'])}). With them dropped, it is {num(sens['effect_clean'], 3)} "
                  f"({pval(sens['p_clean'])}).",
                  "The conclusion is the same." if sens["same_conclusion"]
                  else "The conclusion CHANGES. The duplicates matter. Say so when you present this."]
        else:
            L.append(f"Not run: {sens.get('why', 'no duplicates were removed')}.")
        L.append("")

    L += ["## What could still be wrong", "",
          "- This is one dataset. A sample of it, not the whole world.",
          "- The data are observed, not from an experiment. Other factors may explain a gap.",
          "- Only one test was run, so there is no multiple-testing adjustment.",
          "- Wrong totals, outliers and missing values listed above were not fixed.", ""]
    if run["charts"]:
        L += ["## Charts", ""] + [f"![{c}]({c})" for c in run["charts"]] + [""]
    L += ["## Files", "",
          "- `checks.json`: every check with its numbers", "- `log.jsonl`: every step, input and output",
          "- `clean_data.csv`: cleaned table (first column `raw_row` = row number in the raw file)", ""]
    return "\n".join(L)
