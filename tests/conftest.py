import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

N_DUPLICATES = 5
N_WRONG_TOTALS = 4


def make_good(n=200, seed=1):
    """Clean data: no planted problems. Checks must PASS on it."""
    rng = np.random.default_rng(seed)
    quantity = rng.integers(1, 6, n)
    price = np.round(rng.normal(50, 5, n), 2)
    return pd.DataFrame({
        "order_id": np.arange(1, n + 1),
        "channel": rng.choice(["online", "store"], n),
        "quantity": quantity,
        "unit_price": price,
        "total": np.round(quantity * price, 2),
        "wait_days": np.round(rng.normal(5, 1, n), 1),
    })


def make_bad(seed=1):
    """Same shape as make_good, with planted problems that checks MUST flag:
    5 duplicate rows, 4 wrong totals, a skewed column, messy labels."""
    rng = np.random.default_rng(seed)
    df = make_good(seed=seed)
    df.loc[[10, 20, 30, 40], "total"] += 25.0                 # wrong totals
    df["wait_days"] = np.round(rng.lognormal(1.0, 1.0, len(df)), 1)  # skewed
    df.loc[[3, 7, 11], "channel"] = ["Online", "online ", "STORE"]    # messy labels
    return pd.concat([df, df.iloc[[50, 60, 70, 80, 90]]], ignore_index=True)  # duplicates


@pytest.fixture
def good_df():
    return make_good()


@pytest.fixture
def bad_df():
    return make_bad()


@pytest.fixture
def sample_csv():
    return Path(__file__).resolve().parent.parent / "examples" / "sales_sample.csv"


@pytest.fixture(autouse=True)
def no_api_key(monkeypatch):
    """No test may use a real key or the network."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
