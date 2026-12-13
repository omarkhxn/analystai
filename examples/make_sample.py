"""Build examples/sales_sample.csv with KNOWN, planted problems.

Run: python examples/make_sample.py
The seed is fixed, so the file is the same every time.

Planted problems (the checks should find every one of them):
  * 12 exact duplicate rows
  * 8 rows where total != quantity * unit_price
  * messy spellings in channel and region ('Online', 'online ', ' South')
  * delivery_days and total are skewed (a few very large values)
  * delivery_days rises with quantity (a real relationship the correlation should find)
  * about 8% of customer_rating is missing
"""
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
N = 300

dates = pd.to_datetime("2025-01-01") + pd.to_timedelta(rng.integers(0, 365, N), unit="D")
month_index = dates.month - 1
channel = rng.choice(["online", "store"], N, p=[0.55, 0.45])
price = np.round(rng.lognormal(3.0, 0.5, N) * (1 + 0.02 * month_index) * np.where(channel == "online", 1.15, 1.0), 2)
quantity = rng.integers(1, 9, N)

df = pd.DataFrame({
    "order_id": np.arange(1001, 1001 + N),
    "order_date": dates.strftime("%Y-%m-%d"),
    "region": rng.choice(["North", "South", "East", "West"], N),
    "channel": channel,
    "quantity": quantity,
    "unit_price": price,
    "total": np.round(quantity * price, 2),
    "delivery_days": np.round(rng.lognormal(1.0, 0.7, N) * (0.6 + 0.15 * quantity), 1),
    "customer_rating": rng.integers(1, 6, N).astype(float),
}).sort_values("order_date", kind="stable").reset_index(drop=True)

# planted problem: missing ratings
df.loc[rng.choice(N, 24, replace=False), "customer_rating"] = np.nan
# planted problem: wrong totals
wrong = rng.choice(N, 8, replace=False)
df.loc[wrong, "total"] = np.round(df.loc[wrong, "total"] * rng.uniform(1.3, 2.0, 8), 2)
# planted problem: messy spellings
for column, variants in {"channel": ["Online", "online ", "ONLINE", "Store", "store "],
                         "region": [" South", "north", "EAST", "West "]}.items():
    for row in rng.choice(N, 25, replace=False):
        base = str(df.at[row, column]).strip().lower()
        options = [v for v in variants if v.strip().lower() == base]
        if options:
            df.at[row, column] = options[rng.integers(len(options))]
# planted problem: 12 exact duplicate rows
copies = df.sample(12, random_state=7)
df = pd.concat([df, copies]).sort_values("order_id", kind="stable").reset_index(drop=True)

out = Path(__file__).parent / "sales_sample.csv"
df.to_csv(out, index=False)
print(f"Wrote {out} with {len(df)} rows")
