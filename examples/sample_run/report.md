# Analysis report

**Question:** Do online orders have a different order total than store orders?
**File:** sales_sample.csv

## Short answer

- The median total is 13.47 higher for online than for store.
- The 95% confidence interval for that gap is -8.60 to 34.00.
- The data do not show a clear difference (p = 0.293). That does not prove there is none. The interval shows what the data could still hide. The cut-off for 'significant' was set at 0.05 before the test.
- Effect size: rank-biserial correlation = 0.07, which is negligible.
- Warning: 'total' failed the check 'total = quantity * unit_price' on 8 rows. Those rows were kept, so check the result with care.

## The data

The file has 312 rows and 9 columns. 12 of 28 data-quality checks failed.

| Check | Column | Rows affected | What it means |
|---|---|---|---|
| duplicate_rows | (all columns) | 12 | 12 rows are exact copies of an earlier row. |
| duplicate_key | order_id | 12 | 12 rows repeat a value of 'order_id' seen earlier. |
| missing_values | customer_rating | 24 | 7.69% missing (limit 5.0%). |
| column_math | total = quantity * unit_price | 8 | 8 rows differ by more than 0.01. |
| outliers_iqr | unit_price | 18 | 18 values (5.8%) sit outside -7.35 to 55.02. |
| skew | unit_price | n/a | skew = 1.59 (limit 1.0). Lopsided: a few large values pull the mean. Prefer medians and rank tests. |
| outliers_iqr | total | 15 | 15 values (4.8%) sit outside -112.16 to 312.32. |
| skew | total | n/a | skew = 1.74 (limit 1.0). Lopsided: a few large values pull the mean. Prefer medians and rank tests. |
| outliers_iqr | delivery_days | 15 | 15 values (4.8%) sit outside -4.60 to 12.20. |
| skew | delivery_days | n/a | skew = 2.98 (limit 1.0). Lopsided: a few large values pull the mean. Prefer medians and rank tests. |
| label_variants | region | 25 | 4 spellings differ only by case or spaces (e.g. [('EAST', 'East'), ('north', 'North')]). |
| label_variants | channel | 25 | 5 spellings differ only by case or spaces (e.g. [('Online', 'online'), ('online ', 'online')]). |

## What I changed

Only two fixes are applied. Both can be undone. The raw file is untouched.

- Dropped 12 rows that were exact copies of an earlier row (listed in `removed_rows.csv`).
- Changed 50 cells so spellings match, e.g. 'West ' to 'West', ' South' to 'South', 'north' to 'North' (listed in `cleaning_changes.csv`).
- Rows used in the analysis: 300.

**Flagged but NOT changed.** A person who knows the business must decide:

- missing_values on customer_rating: 7.69% missing (limit 5.0%).
- column_math on total = quantity * unit_price: 8 rows differ by more than 0.01.
- outliers_iqr on unit_price: 18 values (5.8%) sit outside -7.35 to 55.02.
- skew on unit_price: skew = 1.59 (limit 1.0). Lopsided: a few large values pull the mean. Prefer medians and rank tests.
- outliers_iqr on total: 15 values (4.8%) sit outside -112.16 to 312.32.
- skew on total: skew = 1.74 (limit 1.0). Lopsided: a few large values pull the mean. Prefer medians and rank tests.
- outliers_iqr on delivery_days: 15 values (4.8%) sit outside -4.60 to 12.20.
- skew on delivery_days: skew = 2.98 (limit 1.0). Lopsided: a few large values pull the mean. Prefer medians and rank tests.

## How the analysis was chosen

- Planner: rules. Comparison words or group values in the question. The test is chosen from the data (Welch t-test if roughly normal, otherwise Mann-Whitney).
- Note: No ANTHROPIC_API_KEY set. Using the rule-based planner.
- Test used: mannwhitney. At least one group is clearly skewed, so Mann-Whitney is safer than a t-test.

## Numbers

| Group | n | mean | median | sd | skew |
|---|---|---|---|---|---|
| online | 155 | 125.96 | 98.52 | 107.57 | 1.73 |
| store | 145 | 108.85 | 85.05 | 85.33 | 1.57 |

## Are the test's assumptions met?

| Assumption | Met? | Detail |
|---|---|---|
| normality of 'total' in online | NO | Shapiro p = 0.000, skew = 1.73, n = 155 |
| normality of 'total' in store | NO | Shapiro p = 0.000, skew = 1.57, n = 145 |
| equal spread (information only, Welch does not need it) | yes | Levene p = 0.117 |
| enough rows per group (30 or more) | yes | n = 155 and 145 |
| test choice | yes | At least one group is clearly skewed, so Mann-Whitney is safer than a t-test. |

## Was it checked a second way?

The key numbers were recomputed in SQL from the raw CSV file read directly by DuckDB. 11 of 11 match.
All match.

## Does cleaning change the answer?

With the duplicate rows kept, the effect is 0.065 (p = 0.324). With them dropped, it is 0.070 (p = 0.293).
The conclusion is the same.

## What could still be wrong

- This is one dataset. A sample of it, not the whole world.
- The data are observed, not from an experiment. Other factors may explain a gap.
- Only one test was run, so there is no multiple-testing adjustment.
- Wrong totals, outliers and missing values listed above were not fixed.

## Charts

![chart_spread.png](chart_spread.png)
![chart_result.png](chart_result.png)

## Files

- `checks.json`: every check with its numbers
- `log.jsonl`: every step, input and output
- `clean_data.csv`: cleaned table (first column `raw_row` = row number in the raw file)
