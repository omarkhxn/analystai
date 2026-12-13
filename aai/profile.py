"""Step 1: describe the data. Pure counting, no judgement."""
import re

import pandas as pd

MAX_CATEGORIES = 20  # more distinct values than this = free text, not a category
SKEW_LIMIT = 1.0     # |skew| above this = clearly lopsided


def column_kind(s):
    """Return 'numeric', 'date', 'category' or 'text'."""
    if pd.api.types.is_bool_dtype(s):
        return "category"
    if pd.api.types.is_numeric_dtype(s):
        return "numeric"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "date"
    values = s.dropna().astype(str)
    if len(values) and values.str.match(r"^\d{4}-\d{1,2}-\d{1,2}").mean() >= 0.9:
        return "date"
    spellings = values.str.split().str.join(" ").str.lower()
    if spellings.nunique() <= MAX_CATEGORIES:
        return "category"
    return "text"


def numeric_stats(s):
    """Summary numbers plus the IQR outlier count (outside 1.5 x IQR)."""
    x = s.dropna().astype(float)
    if x.empty:
        return {}
    q1, q3 = x.quantile(0.25), x.quantile(0.75)
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return {
        "min": x.min(), "max": x.max(), "mean": x.mean(), "median": x.median(),
        "std": x.std(), "skew": x.skew(),
        "outlier_fence_low": low, "outlier_fence_high": high,
        "outliers_iqr": int(((x < low) | (x > high)).sum()),
    }


def profile(df):
    """Profile a DataFrame. Returns plain dicts and numbers only."""
    columns = []
    for name in df.columns:
        s = df[name]
        info = {
            "name": name,
            "dtype": str(s.dtype),
            "kind": column_kind(s),
            "missing": int(s.isna().sum()),
            "missing_pct": round(100 * s.isna().mean(), 2),
            "unique": int(s.nunique()),
        }
        if info["kind"] == "numeric":
            info.update(numeric_stats(s))
        elif info["kind"] == "category":
            counts = s.value_counts().head(5)
            info["top_values"] = {str(k): int(v) for k, v in counts.items()}
        elif info["kind"] == "date":
            parsed = pd.to_datetime(s, errors="coerce")
            info["min_date"] = str(parsed.min().date()) if parsed.notna().any() else None
            info["max_date"] = str(parsed.max().date()) if parsed.notna().any() else None
        columns.append(info)
    return {
        "rows": int(len(df)),
        "n_columns": int(df.shape[1]),
        "duplicate_rows": int(df.duplicated().sum()),
        "columns": columns,
    }


def guess_key_columns(df):
    """Columns named 'id' or ending in '_id' are treated as row keys."""
    return [c for c in df.columns if re.search(r"(^|_)id$", str(c).lower())]
