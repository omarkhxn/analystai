"""Step 3: cleaning. Only two fixes, both documented and reversible.

1. Drop exact duplicate rows (keep the first copy).
2. Make spellings consistent ('online ', 'ONLINE' -> 'online').

Everything else the checks flag (wrong totals, outliers, missing values,
negatives) is left alone and reported, because the right fix needs a person
who knows the business.

Reversible: removed rows are saved whole, and every changed cell is saved as
(raw_row, column, old, new). reverse() rebuilds the raw table from them.
The raw file is never written.
"""
import pandas as pd

from .checks import find_label_variants


def drop_exact_duplicates(df):
    """Return (kept rows, removed rows). The index stays the raw row number."""
    mask = df.duplicated()
    return df[~mask], df[mask]


def build_label_map(df, prof):
    """{column: {raw spelling: canonical spelling}} for category columns."""
    label_map = {}
    for c in prof["columns"]:
        s = df[c["name"]]
        if c["kind"] == "category" and not pd.api.types.is_bool_dtype(s):
            mapping = find_label_variants(s)
            if mapping:
                label_map[c["name"]] = mapping
    return label_map


def apply_label_map(df, label_map):
    """Return (new frame, list of change records)."""
    out = df.copy()
    changes = []
    for column, mapping in label_map.items():
        before = out[column]
        after = before.map(lambda v: mapping.get(v, v))
        for row in before.index[before.notna() & (before != after)]:
            changes.append({"raw_row": row, "column": column,
                            "old": before[row], "new": after[row]})
        out[column] = after
    return out, changes


def reverse(clean_df, changes, removed):
    """Undo both fixes. The result equals the raw table."""
    out = clean_df.copy()
    for change in changes:
        out.loc[change["raw_row"], change["column"]] = change["old"]
    return pd.concat([out, removed]).sort_index()
