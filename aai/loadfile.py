"""Read the input file. The raw file is only ever read, never written."""
import hashlib
from pathlib import Path

import pandas as pd


def load_table(path):
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(path)
    raise ValueError(f"Unsupported file type '{suffix}'. Use .csv or .xlsx.")


def file_sha256(path):
    """Fingerprint of the raw file. If it changes, this value changes."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
