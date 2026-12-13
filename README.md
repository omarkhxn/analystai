# AnalystAI

> **In plain words:** A small Python tool that answers a question about a CSV file and shows every step: it checks the data, cleans it, and checks the answer a second way in SQL. 42 tests.

A small tool that answers a question about a CSV or Excel file **and shows its working**.

It is not a product. It is a short, readable repo I built to show one habit: use AI if you like,
but check it. Test the data. Keep a record of every step. Test the result against the source.
Say how unsure you are.

> Built with AI assistance (Claude Code); I designed and verified the checks.

About 1,500 lines of Python in `aai/`, one module per step. Every file is short enough to read in one sitting.

## What it does

```
python analystai.py data.csv --question "Do online orders have a different order total than store orders?"
```

1. **Profile**: rows, columns, types, missing values, duplicates, ranges, outliers (IQR rule), category counts.
2. **Data-quality checks**: pass or fail per rule, with the number of rows affected. Rules are plain data and can be overridden with `--rules my_rules.json`.
3. **Cleaning**: only two fixes, both documented and reversible. Drop exact duplicate rows. Make spellings match (`Online `, `ONLINE` become `online`). Clean data goes to a **new** file. The raw file is never written.
4. **Plan**: if `ANTHROPIC_API_KEY` is set, Claude (`claude-sonnet-5-5`) proposes the analysis as JSON. Otherwise a rule-based planner does it. The tool works fully without a key.
5. **Run**: pandas, scipy, statsmodels. Reports the estimate, a 95% confidence interval and an effect size, not only a p-value.
6. **Verify**: the key numbers are recomputed a second way, in DuckDB SQL on the raw file. Any mismatch is flagged. Test assumptions are checked and shown.
7. **Output folder**: `report.md`, charts (png), `checks.json`, `log.jsonl`.
8. **Ask**: `python analystai.py ask <run_folder> "why did you drop those rows?"` answers from the log and cites log entries.

## Run it

You need Python 3.12 (the version I tested).

**Windows (PowerShell):**

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python analystai.py examples/sales_sample.csv --question "Do online orders have a different order total than store orders?" --out runs/demo
python analystai.py ask runs/demo "why did you drop those rows?"
python -m pytest -q
```

**Mac / Linux:**

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python analystai.py examples/sales_sample.csv --question "Do online orders have a different order total than store orders?" --out runs/demo
python analystai.py ask runs/demo "why did you drop those rows?"
python -m pytest -q
```

It works without any key. Add `ANTHROPIC_API_KEY` only if you want Claude to plan the analysis.

Other questions that work on the sample file:

- `"Is delivery time related to quantity?"` runs a correlation.
- `"How has the order total changed over time?"` runs a monthly trend.
- `"Why is the sky blue?"` is refused. The report says why and still includes the data checks.

Options: `--out FOLDER`, `--rules FILE.json`, `--no-ai` (never call Claude, even if a key is set).

## Data

There is no external dataset. `examples/make_sample.py` generates a synthetic sales file (312 rows) with known problems planted on purpose. Nothing in it is real customer data, so there is no data licence to worry about. Bring your own CSV or Excel file to use it on real data.

## The example

`examples/make_sample.py` builds `examples/sales_sample.csv` (312 rows) with problems **planted on purpose**, so you can see the checks catch them:

| Planted problem | How many | Caught by |
|---|---|---|
| Exact duplicate rows | 12 | `duplicate_rows` |
| Total that does not equal quantity x unit price | 8 | `column_math` |
| Spellings that differ by case or space (`Online `, `ONLINE`) | 50 cells | `label_variants` |
| Skewed columns (`total`, `delivery_days`) | | `skew`, `outliers_iqr` |
| Missing `customer_rating` | 24 rows | `missing_values` |

`examples/sample_run/` is a real run on that file. Start with `report.md`, then look at `log.jsonl`.

What that run says (from `examples/sample_run/report.md`): the median order total is 13.47 higher online than in store, with a 95% confidence interval of -8.60 to 34.00 and p = 0.293. The tool says the data do not show a clear difference, and that this does not prove there is none. Both groups are skewed, so it used Mann-Whitney instead of a t-test. All 11 SQL cross-checks matched. Keeping the duplicates in would not have changed the conclusion.

## Output folder

| File | What it is |
|---|---|
| `report.md` | Plain-English answer, data problems, what was changed, assumptions, verification, what could still be wrong |
| `checks.json` | Every data check, assumption check, SQL cross-check and the duplicates sensitivity run |
| `log.jsonl` | One line per step: why, inputs, outputs, and the exact AI prompt and response if AI was used |
| `chart_spread.png`, `chart_result.png` | Spread of the numbers (shows skew) and the result |
| `clean_data.csv` | Cleaned table. First column `raw_row` is the row number in the raw file |
| `cleaning_changes.csv`, `removed_rows.csv` | Every changed cell and every removed row, so the cleaning can be undone |

## Design choices

- **Checks report, cleaning acts, and the two are separate.** Checks never change data.
- **Only fix what has one obviously right answer.** A duplicate row and a spelling variant have one right answer. A wrong total could be a wrong quantity, a wrong price or a wrong total. Only a person who knows the business can say. So it is flagged, kept and shown as a warning when it touches the analysed column.
- **Reversible cleaning.** `clean.reverse()` rebuilds the raw table from the clean one plus the two change files. A test proves the round trip is exact.
- **Verification uses a different tool and a different input.** Pandas on the clean table is the first way. DuckDB SQL on the raw CSV (with `SELECT DISTINCT` and `lower(trim())`) plus hand-written formulas is the second. A bug would have to be made twice.
- **The test is chosen from the data.** Welch's t-test if both groups look normal enough (Shapiro p above 0.05, or 30+ rows with small skew). Otherwise Mann-Whitney. An AI request for Welch can be downgraded to Mann-Whitney but never upgraded the other way.
- **An AI plan is untrusted input.** It is validated against the real columns and types. Invented columns are rejected and the rule-based planner takes over. The rejected reply is still logged.
- **Significance cut-off is fixed at 0.05 in code**, before any data is seen. Bootstrap uses a fixed seed, so the same data gives the same interval.
- **Sensitivity run.** The analysis is repeated with duplicates kept, and the report says whether the conclusion changes.

## Privacy

With a key, **the question, the column names and summary statistics are sent to Anthropic's API**. Raw data rows are not sent. This is enforced in `aai/llm.py`:

- `plan_payload()` is given only the profile (counts and stats). It never receives the DataFrame, so it cannot send rows.
- Only whitelisted profile keys are included (`SAFE_COLUMN_KEYS`). Category values are included only for columns with 20 or fewer distinct values.
- For `ask`, the log is sent. The log holds counts, row numbers and label spellings, not row contents. File names are logged without folder paths.
- `tests/test_planner_and_privacy.py` plants a fake name column and checks it never appears in the request.

The key is read by the Anthropic SDK from `ANTHROPIC_API_KEY`. The tool never prints, logs or stores it. Use `--no-ai` to be sure nothing is sent.

## Limits

- Three analyses only: compare two groups, a monthly trend, a correlation. Anything else is refused.
- Comparing groups looks at two groups. With more than two, it compares the two named in the question, or the two largest, and says so. It does not run pairwise tests or adjust for multiple tests.
- The trend is a straight line through monthly averages. With 12 months that is 12 points. It ignores seasonality.
- Ordinal data (such as 1 to 5 ratings) is treated as numbers. A t-test on a 1 to 5 rating is a simplification.
- Observed data only. The tool cannot say that one thing causes another, and the report says so.
- The keyword search behind `ask` without a key is simple word matching. It finds the right log entry for plain questions and misses oddly worded ones. With a key, Claude answers from the log and must cite entries.
- Only CSV input gets the "read the raw file directly" SQL check. For Excel, DuckDB reads the parsed raw table instead. It is still a second implementation, but a weaker one.
- Default rules include `total = quantity * unit_price` and run only if those columns exist. For other data, write your own `--rules` file.
- The verification catches calculation bugs. It does not catch a wrong question, or a data problem the checks do not look for.

## Repo map

```
analystai.py            command line (run and ask)
aai/runlog.py           append-only log.jsonl
aai/loadfile.py         read csv / xlsx, file fingerprint
aai/profile.py          step 1: profile
aai/checks.py           step 2: data-quality rules
aai/clean.py            step 3: the two reversible fixes
aai/planner.py          step 4: rule-based planner, Claude planner, plan validation
aai/llm.py              the only code that talks to Anthropic (privacy rules live here)
aai/runner.py           step 5: the statistics
aai/verify.py           step 6: second-way recomputation in SQL
aai/charts.py, report.py  step 7: charts and report.md
aai/ask.py              answer questions from the log
aai/pipeline.py         the whole run in order
tests/                  pytest, including the known-bad dataset
examples/               sample data generator, sample data, one finished run
```

## Tests

```
python -m pytest -q
```

No test uses the network or a real key. The AI paths are tested with a fake client that records what would have been sent.

## Licence

Code: MIT (see `LICENSE`).
