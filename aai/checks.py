"""Step 2: data-quality checks. Each rule returns pass or fail with rows affected.

Rules are plain data (DEFAULT_RULES). Override any of them with a JSON file
passed as --rules. Checks only report. They never change the data.
"""
import pandas as pd

from .profile import SKEW_LIMIT, guess_key_columns

DEFAULT_RULES = {
    "key_columns": None,          # None = guess columns named id or *_id
    "missing_max_pct": 5.0,       # a column with more missing than this fails
    "outlier_max_pct": 2.0,       # more IQR outliers than this share of rows fails
    "skew_max": SKEW_LIMIT,       # |skew| above this fails
    "non_negative": None,         # None = numeric columns whose name has a hint below
    "non_negative_name_hints": ["quantity", "qty", "price", "amount", "total",
                                "revenue", "cost", "days", "count"],
    # result must equal the product of the factors, within the tolerance
    "column_math": [
        {"result": "total", "factors": ["quantity", "unit_price"], "tolerance": 0.01}
    ],
    "label_variants": True,       # 'Online', 'online ' and 'ONLINE' are one label
}


def load_rules(path=None):
    """Defaults, with any keys from the JSON file on top."""
    import json
    rules = dict(DEFAULT_RULES)
    if path:
        with open(path, encoding="utf-8") as f:
            rules.update(json.load(f))
    return rules


def _result(rule, column, ok, affected, detail, rows=()):
    return {
        "rule": rule,
        "column": column,
        "status": "pass" if ok else "fail",
        "rows_affected": None if affected is None else int(affected),
        "detail": detail,
        "example_rows": [int(r) for r in list(rows)[:5]],  # raw row numbers, never values
    }


def _skipped(rule, column, why):
    return {"rule": rule, "column": column, "status": "skipped",
            "rows_affected": None, "detail": why, "example_rows": []}


def find_label_variants(s):
    """Spellings that differ only by case or spaces. Returns {raw: canonical}.

    The canonical spelling is the most common one (ties: alphabetical),
    with leading, trailing and doubled spaces removed.
    """
    values = s.dropna().astype(str)
    tidy = values.str.split().str.join(" ")
    mapping = {}
    for _, group in tidy.groupby(tidy.str.lower()):
        counts = group.value_counts()
        canonical = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        for raw in values[group.index].unique():
            if raw != canonical:
                mapping[raw] = canonical
    return mapping


def run_checks(df, prof, rules):
    """Run every rule. Returns a list of result dicts."""
    out = []
    kinds = {c["name"]: c["kind"] for c in prof["columns"]}
    keys = rules["key_columns"] if rules["key_columns"] is not None else guess_key_columns(df)
    numeric = [c for c in df.columns if kinds[c] == "numeric" and c not in keys]

    # 1. exact duplicate rows
    dup_mask = df.duplicated()
    out.append(_result("duplicate_rows", "(all columns)", dup_mask.sum() == 0, dup_mask.sum(),
                       f"{dup_mask.sum()} rows are exact copies of an earlier row.",
                       df.index[dup_mask]))

    # 2. duplicate keys
    if not keys:
        out.append(_skipped("duplicate_key", "(none)", "No id column found."))
    for key in keys:
        mask = df[key].duplicated() & df[key].notna()
        out.append(_result("duplicate_key", key, mask.sum() == 0, mask.sum(),
                           f"{mask.sum()} rows repeat a value of '{key}' seen earlier.",
                           df.index[mask]))

    # 3. missing values
    for c in prof["columns"]:
        ok = c["missing_pct"] <= rules["missing_max_pct"]
        out.append(_result("missing_values", c["name"], ok, c["missing"],
                           f"{c['missing_pct']}% missing (limit {rules['missing_max_pct']}%).",
                           df.index[df[c["name"]].isna()]))

    # 4. values that cannot be negative
    hints = rules["non_negative_name_hints"]
    if rules["non_negative"] is not None:
        must_be_positive = [c for c in rules["non_negative"] if c in df.columns]
    else:
        must_be_positive = [c for c in numeric if any(h in c.lower() for h in hints)]
    for c in must_be_positive:
        mask = df[c] < 0
        out.append(_result("non_negative", c, mask.sum() == 0, mask.sum(),
                           f"{mask.sum()} rows have a negative '{c}'.", df.index[mask]))

    # 5. column arithmetic (e.g. total = quantity * unit_price)
    for rule in rules["column_math"]:
        name = f"{rule['result']} = " + " * ".join(rule["factors"])
        needed = [rule["result"]] + rule["factors"]
        if not all(c in df.columns for c in needed):
            out.append(_skipped("column_math", name, "A needed column is not in the file."))
            continue
        expected = df[rule["factors"]].prod(axis=1, skipna=False)
        gap = (df[rule["result"]] - expected).abs()
        mask = gap > rule["tolerance"]
        out.append(_result("column_math", name, mask.sum() == 0, mask.sum(),
                           f"{mask.sum()} rows differ by more than {rule['tolerance']}.",
                           df.index[mask]))

    # 6. outliers (IQR rule) and 7. skew
    for c in prof["columns"]:
        if c["name"] not in numeric or "outliers_iqr" not in c:
            continue
        pct = 100 * c["outliers_iqr"] / max(prof["rows"] - c["missing"], 1)
        out.append(_result("outliers_iqr", c["name"], pct <= rules["outlier_max_pct"],
                           c["outliers_iqr"],
                           f"{c['outliers_iqr']} values ({pct:.1f}%) sit outside "
                           f"{c['outlier_fence_low']:.2f} to {c['outlier_fence_high']:.2f}."))
        skew = c["skew"]
        out.append(_result("skew", c["name"], abs(skew) <= rules["skew_max"], None,
                           f"skew = {skew:.2f} (limit {rules['skew_max']}). "
                           + ("Lopsided: a few large values pull the mean. Prefer medians and rank tests."
                              if abs(skew) > rules["skew_max"] else "Roughly symmetric.")))

    # 8. spelling variants in category columns
    if rules["label_variants"]:
        for c in prof["columns"]:
            if c["kind"] != "category" or pd.api.types.is_bool_dtype(df[c["name"]]):
                continue
            mapping = find_label_variants(df[c["name"]])
            mask = df[c["name"]].isin(list(mapping))
            out.append(_result("label_variants", c["name"], not mapping, mask.sum(),
                               f"{len(mapping)} spellings differ only by case or spaces "
                               f"(e.g. {list(mapping.items())[:2]})." if mapping
                               else "All spellings are consistent.", df.index[mask]))
    return out


def summarise(checks):
    return {
        "passed": sum(c["status"] == "pass" for c in checks),
        "failed": sum(c["status"] == "fail" for c in checks),
        "skipped": sum(c["status"] == "skipped" for c in checks),
    }
