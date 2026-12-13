"""Step 6: recompute the key numbers a second, independent way.

First way: pandas / scipy on the CLEAN table (runner.py).
Second way: DuckDB SQL on the RAW source file, applying the same documented
fixes in SQL (SELECT DISTINCT for exact duplicates, lower(trim()) for labels),
then the formulas written out by hand. If both agree, a bug would have to be
made twice in two different tools. Any mismatch is flagged "fail".
"""
import numpy as np
import pandas as pd
import duckdb
from scipy import stats

from .runner import ALPHA


def q(name):
    """Quote a column name for SQL."""
    return '"' + str(name).replace('"', '""') + '"'


def compare_numbers(name, ours, sql, tol=1e-6):
    ok = bool(np.isclose(ours, sql, rtol=tol, atol=1e-9))
    return {"name": name, "pandas": float(ours), "sql": float(sql),
            "status": "pass" if ok else "fail"}


def open_source(raw_path, raw_df):
    """DuckDB connection with a view `src` = raw data, exact duplicates removed."""
    con = duckdb.connect()
    if raw_path is not None and str(raw_path).lower().endswith(".csv"):
        path = str(raw_path).replace("'", "''")
        con.execute(f"CREATE VIEW src AS SELECT DISTINCT * FROM read_csv_auto('{path}', header=true)")
        how = "the raw CSV file read directly by DuckDB"
    else:  # Excel: DuckDB reads the parsed raw table instead of the file
        con.register("raw_df", raw_df)
        con.execute("CREATE VIEW src AS SELECT DISTINCT * FROM raw_df")
        how = "the raw table (Excel input) held in DuckDB"
    return con, how


def verify(clean_df, plan, result, raw_path, raw_df):
    """Return a list of {name, pandas, sql, status}. Does not change `result`."""
    con, how = open_source(raw_path, raw_df)
    checks = [compare_numbers("row count after dropping exact duplicates",
                              len(clean_df), con.execute("SELECT count(*) FROM src").fetchone()[0])]
    method = plan["method"]
    if method == "compare_groups":
        checks += verify_compare(con, clean_df, plan, result)
    elif method == "trend":
        checks += verify_trend(con, plan, result)
    elif method == "correlation":
        checks += verify_correlation(con, clean_df, plan, result)
    return {"source": how, "checks": checks}


def verify_compare(con, clean_df, plan, result):
    g, y = plan["group"], plan["outcome"]
    levels = [lvl.lower() for lvl in plan["levels"]]
    rows = con.execute(
        f"SELECT lower(trim(CAST({q(g)} AS VARCHAR))) AS grp, count({q(y)}), avg({q(y)}), "
        f"stddev_samp({q(y)}), median({q(y)}) FROM src "
        f"WHERE lower(trim(CAST({q(g)} AS VARCHAR))) IN (?, ?) GROUP BY 1", levels).fetchall()
    sql = {r[0]: r[1:] for r in rows}
    checks = []
    for level in plan["levels"]:
        mine = result["groups"][level]
        n, mean, sd, med = sql[level.lower()]
        checks += [compare_numbers(f"{level}: n", mine["n"], n),
                   compare_numbers(f"{level}: mean", mine["mean"], mean),
                   compare_numbers(f"{level}: sd", mine["sd"], sd),
                   compare_numbers(f"{level}: median", mine["median"], med)]
    if result["test"] == "welch":
        (na, ma, sa, _), (nb, mb, sb, _) = sql[levels[0]], sql[levels[1]]
        va, vb = sa ** 2 / na, sb ** 2 / nb
        se = np.sqrt(va + vb)
        dof = (va + vb) ** 2 / (va ** 2 / (na - 1) + vb ** 2 / (nb - 1))
        diff = ma - mb
        t = diff / se
        half = stats.t.ppf(1 - ALPHA / 2, dof) * se
        checks += [compare_numbers("Welch t from SQL aggregates", result["statistic"], t),
                   compare_numbers("Welch p from SQL aggregates", result["p"], 2 * stats.t.sf(abs(t), dof)),
                   compare_numbers("mean difference", result["difference"], diff),
                   compare_numbers("CI low", result["ci_low"], diff - half),
                   compare_numbers("CI high", result["ci_high"], diff + half)]
    else:
        # Mann-Whitney U written out by hand from ranks: U = R1 - n1(n1+1)/2
        a, b = _two_groups(clean_df, plan)
        ranks = stats.rankdata(np.concatenate([a, b]))
        u_hand = ranks[:len(a)].sum() - len(a) * (len(a) + 1) / 2
        checks.append(compare_numbers("Mann-Whitney U (scipy vs ranks by hand)", result["statistic"], u_hand))
        checks.append(compare_numbers("median difference vs SQL medians",
                                      result["difference"], sql[levels[0]][3] - sql[levels[1]][3]))
    return checks


def _two_groups(df, plan):
    g, y = plan["group"], plan["outcome"]
    a, b = plan["levels"]
    return (pd.to_numeric(df.loc[df[g].astype(str) == a, y], errors="coerce").dropna().values,
            pd.to_numeric(df.loc[df[g].astype(str) == b, y], errors="coerce").dropna().values)


def verify_trend(con, plan, result):
    t, y = plan["time"], plan["outcome"]
    rows = con.execute(
        f"SELECT strftime(date_trunc('month', CAST({q(t)} AS DATE)), '%Y-%m') AS m, avg({q(y)}), count({q(y)}) "
        f"FROM src WHERE {q(t)} IS NOT NULL AND {q(y)} IS NOT NULL GROUP BY 1 ORDER BY 1").fetchall()
    sql_means = {r[0]: r[1] for r in rows}
    ours = {k: v["mean"] for k, v in result["monthly"].items()}
    checks = [compare_numbers("number of months", len(ours), len(sql_means))]
    worst = max((abs(ours[m] - sql_means[m]) for m in ours if m in sql_means), default=float("nan"))
    checks.append(compare_numbers("largest gap between monthly means (should be 0)", worst, 0.0))
    months = sorted(sql_means)
    num = [int(m[:4]) * 12 + int(m[5:]) for m in months]
    slope = np.polyfit(np.array(num) - num[0], [sql_means[m] for m in months], 1)[0]
    checks.append(compare_numbers("slope per month (statsmodels vs numpy on SQL means)",
                                  result["slope_per_month"], slope))
    return checks


def verify_correlation(con, clean_df, plan, result):
    x, y = plan["x"], plan["y"]
    r_sql, n_sql = con.execute(
        f"SELECT corr({q(x)}, {q(y)}), count(*) FROM src WHERE {q(x)} IS NOT NULL AND {q(y)} IS NOT NULL"
    ).fetchone()
    d = clean_df[[x, y]].apply(pd.to_numeric, errors="coerce").dropna()
    rho_hand = np.corrcoef(stats.rankdata(d[x]), stats.rankdata(d[y]))[0, 1]
    return [compare_numbers("rows used", result["n"], n_sql),
            compare_numbers("Pearson r (scipy vs SQL corr)", result["pearson_r"], r_sql),
            compare_numbers("Spearman rho (scipy vs Pearson on ranks)", result["spearman_r"], rho_hand)]


def overall(verification):
    return all(c["status"] == "pass" for c in verification["checks"])
