"""Step 5: run the plan with scipy / statsmodels.

Every function returns a plain dict: the numbers, the assumption checks, and
warnings. Nothing here prints or plots. ALPHA is fixed before looking at data.
"""
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.stattools import durbin_watson

from .profile import SKEW_LIMIT

ALPHA = 0.05
BOOTSTRAPS = 2000
SEED = 0  # fixed so the same data gives the same interval every run


class AnalysisError(Exception):
    """The plan cannot run on this data. The message says why."""


def label_effect(value, cuts, labels):
    value = abs(value)
    for cut, label in zip(cuts, labels):
        if value < cut:
            return label
    return labels[-1]


def normal_enough(x):
    """Roughly normal? Shapiro p > 0.05, or a big sample (30+) with small skew."""
    sample = x if len(x) <= 5000 else x.sample(5000, random_state=SEED)
    p = float(stats.shapiro(sample).pvalue) if len(sample) >= 3 else 0.0
    skew = float(x.skew())
    ok = p > ALPHA or (len(x) >= 30 and abs(skew) < SKEW_LIMIT)
    return ok, p, skew


def choose_test(requested, normal_a, normal_b):
    """Pick Welch or Mann-Whitney. A request for Welch can be downgraded, never upgraded."""
    auto = "welch" if (normal_a and normal_b) else "mannwhitney"
    if requested == "mannwhitney":
        return "mannwhitney", "Mann-Whitney was requested. It is valid for any distribution."
    if requested == "welch" and auto == "mannwhitney":
        return auto, "Welch was requested but the data are not normal enough. Used Mann-Whitney."
    if auto == "welch":
        return auto, "Both groups are roughly normal, so Welch's t-test is suitable."
    return auto, "At least one group is clearly skewed, so Mann-Whitney is safer than a t-test."


def describe(x):
    return {"n": int(len(x)), "mean": float(x.mean()), "median": float(x.median()),
            "sd": float(x.std()), "skew": float(x.skew())}


# ---------------------------------------------------------------- compare groups
def run_compare(df, plan):
    g, y = plan["group"], plan["outcome"]
    level_a, level_b = plan["levels"]
    a = pd.to_numeric(df.loc[df[g].astype(str) == level_a, y], errors="coerce").dropna()
    b = pd.to_numeric(df.loc[df[g].astype(str) == level_b, y], errors="coerce").dropna()
    if len(a) < 5 or len(b) < 5:
        raise AnalysisError(f"Fewer than 5 usable rows in a group ({level_a}: {len(a)}, {level_b}: {len(b)}).")

    ok_a, p_a, skew_a = normal_enough(a)
    ok_b, p_b, skew_b = normal_enough(b)
    test, test_reason = choose_test(plan.get("test", "auto"), ok_a, ok_b)
    levene_p = float(stats.levene(a, b).pvalue)

    assumptions = [
        {"name": f"normality of '{y}' in {level_a}", "ok": ok_a,
         "detail": f"Shapiro p = {p_a:.3f}, skew = {skew_a:.2f}, n = {len(a)}"},
        {"name": f"normality of '{y}' in {level_b}", "ok": ok_b,
         "detail": f"Shapiro p = {p_b:.3f}, skew = {skew_b:.2f}, n = {len(b)}"},
        {"name": "equal spread (information only, Welch does not need it)", "ok": levene_p > ALPHA,
         "detail": f"Levene p = {levene_p:.3f}"},
        {"name": "enough rows per group (30 or more)", "ok": min(len(a), len(b)) >= 30,
         "detail": f"n = {len(a)} and {len(b)}"},
        {"name": "test choice", "ok": True, "detail": test_reason},
    ]
    result = {"method": "compare_groups", "test": test, "test_reason": test_reason,
              "groups": {level_a: describe(a), level_b: describe(b)},
              "assumptions": assumptions, "warnings": []}

    if test == "welch":
        t, p = stats.ttest_ind(a, b, equal_var=False)
        va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
        se = float(np.sqrt(va + vb))
        dof = float((va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)))
        diff = float(a.mean() - b.mean())
        half = float(stats.t.ppf(1 - ALPHA / 2, dof) * se)
        pooled_sd = float(np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1))
                                  / (len(a) + len(b) - 2)))
        d = diff / pooled_sd
        result.update({"statistic": float(t), "p": float(p), "dof": dof,
                       "difference": diff, "ci_low": diff - half, "ci_high": diff + half,
                       "effect_name": "Cohen's d", "effect": d,
                       "effect_label": label_effect(d, [0.2, 0.5, 0.8], ["negligible", "small", "medium", "large"]),
                       "main": {"effect": diff, "p": float(p)}})
    else:
        res = stats.mannwhitneyu(a, b, alternative="two-sided")
        u = float(res.statistic)
        r = 2 * u / (len(a) * len(b)) - 1  # rank-biserial correlation, -1 to 1
        rng = np.random.default_rng(SEED)
        diffs = [np.median(rng.choice(a.values, len(a))) - np.median(rng.choice(b.values, len(b)))
                 for _ in range(BOOTSTRAPS)]
        low, high = np.percentile(diffs, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
        result.update({"statistic": u, "p": float(res.pvalue),
                       "difference": float(a.median() - b.median()),
                       "ci_low": float(low), "ci_high": float(high),
                       "ci_method": f"bootstrap of the median difference, {BOOTSTRAPS} resamples, seed {SEED}",
                       "effect_name": "rank-biserial correlation", "effect": float(r),
                       "effect_label": label_effect(r, [0.1, 0.3, 0.5], ["negligible", "small", "medium", "large"]),
                       "main": {"effect": float(r), "p": float(res.pvalue)}})
    return result


# ---------------------------------------------------------------- trend
def month_number(period):
    return period.year * 12 + period.month


def run_trend(df, plan):
    t, y = plan["time"], plan["outcome"]
    d = pd.DataFrame({"t": pd.to_datetime(df[t], errors="coerce"),
                      "y": pd.to_numeric(df[y], errors="coerce")}).dropna()
    d["month"] = d["t"].dt.to_period("M")
    monthly = d.groupby("month")["y"].agg(["count", "mean"])
    if len(monthly) < 4:
        raise AnalysisError(f"Only {len(monthly)} months of data. A trend needs at least 4.")
    x = np.array([month_number(m) - month_number(monthly.index[0]) for m in monthly.index])
    fit = sm.OLS(monthly["mean"].values, sm.add_constant(x)).fit()
    slope = float(fit.params[1])
    low, high = fit.conf_int(alpha=ALPHA)[1]
    resid_p = float(stats.shapiro(fit.resid).pvalue)
    dw = float(durbin_watson(fit.resid))
    warnings = []
    if monthly["count"].min() < 10:
        warnings.append(f"The smallest month has only {int(monthly['count'].min())} rows, "
                        "so its average is noisy.")
    return {
        "method": "trend", "months": int(len(monthly)),
        "monthly": {str(k): {"count": int(r["count"]), "mean": float(r["mean"])}
                    for k, r in monthly.iterrows()},
        "slope_per_month": slope, "ci_low": float(low), "ci_high": float(high),
        "intercept": float(fit.params[0]),
        "p": float(fit.pvalues[1]), "r_squared": float(fit.rsquared),
        "slope_pct_of_mean": 100 * slope / float(monthly["mean"].mean()),
        "effect_name": "R squared", "effect": float(fit.rsquared),
        "effect_label": label_effect(fit.rsquared, [0.1, 0.3, 0.5], ["negligible", "small", "medium", "large"]),
        "assumptions": [
            {"name": "residuals roughly normal", "ok": resid_p > ALPHA, "detail": f"Shapiro p = {resid_p:.3f}"},
            {"name": "residuals not autocorrelated (Durbin-Watson near 2)", "ok": 1.5 <= dw <= 2.5,
             "detail": f"Durbin-Watson = {dw:.2f}"},
            {"name": "enough months (12 or more)", "ok": len(monthly) >= 12, "detail": f"{len(monthly)} months"},
        ],
        "warnings": warnings,
        "main": {"effect": slope, "p": float(fit.pvalues[1])},
    }


# ---------------------------------------------------------------- correlation
def fisher_ci(r, n, se_factor=1.0):
    """95% CI for a correlation. se_factor 1.0 = Pearson, 1.06 = Spearman (Bonett-Wright)."""
    z = np.arctanh(r)
    se = np.sqrt(se_factor / (n - 3))
    zcrit = stats.norm.ppf(1 - ALPHA / 2)
    return float(np.tanh(z - zcrit * se)), float(np.tanh(z + zcrit * se))


def run_correlation(df, plan):
    x_col, y_col = plan["x"], plan["y"]
    d = df[[x_col, y_col]].apply(pd.to_numeric, errors="coerce").dropna()
    n = len(d)
    if n < 10:
        raise AnalysisError(f"Only {n} complete rows. A correlation needs at least 10.")
    pearson_r, pearson_p = stats.pearsonr(d[x_col], d[y_col])
    spearman_r, spearman_p = stats.spearmanr(d[x_col], d[y_col])
    skews = {c: float(d[c].skew()) for c in (x_col, y_col)}
    lopsided = any(abs(s) > SKEW_LIMIT for s in skews.values())
    primary = "spearman" if lopsided else "pearson"
    r, p = (spearman_r, spearman_p) if lopsided else (pearson_r, pearson_p)
    low, high = fisher_ci(r, n, 1.06 if lopsided else 1.0)
    return {
        "method": "correlation", "n": int(n), "primary": primary,
        "pearson_r": float(pearson_r), "pearson_p": float(pearson_p),
        "spearman_r": float(spearman_r), "spearman_p": float(spearman_p),
        "r": float(r), "p": float(p), "ci_low": low, "ci_high": high,
        "effect_name": "correlation r", "effect": float(r),
        "effect_label": label_effect(r, [0.1, 0.3, 0.5], ["negligible", "small", "medium", "large"]),
        "assumptions": [
            {"name": f"'{c}' not too lopsided (|skew| at most {SKEW_LIMIT})", "ok": abs(s) <= SKEW_LIMIT,
             "detail": f"skew = {s:.2f}" + ("" if abs(s) <= SKEW_LIMIT else ", so Spearman (rank) is the main result")}
            for c, s in skews.items()
        ] + [{"name": "enough rows (30 or more)", "ok": n >= 30, "detail": f"n = {n}"}],
        "warnings": ["Correlation shows that two columns move together. It does not show that one causes the other."],
        "main": {"effect": float(r), "p": float(p)},
    }


def run_plan(df, plan):
    runners = {"compare_groups": run_compare, "trend": run_trend, "correlation": run_correlation}
    return runners[plan["method"]](df, plan)
