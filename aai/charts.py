"""Charts (png). Two per run: how the numbers are spread, and the result."""
import matplotlib
matplotlib.use("Agg")  # draw to files, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path.name


def spread_chart(df, columns, path):
    """Histogram of each analysed column with mean and median lines (shows skew)."""
    fig, axes = plt.subplots(1, len(columns), figsize=(5.5 * len(columns), 3.8), squeeze=False)
    for ax, col in zip(axes[0], columns):
        x = pd.to_numeric(df[col], errors="coerce").dropna()
        ax.hist(x, bins=30, color="#8aa4c8", edgecolor="white")
        ax.axvline(x.mean(), color="#c0392b", label=f"mean {x.mean():.1f}")
        ax.axvline(x.median(), color="#1e8449", linestyle="--", label=f"median {x.median():.1f}")
        ax.set_title(f"{col} (skew {x.skew():.2f})")
        ax.set_xlabel(col)
        ax.set_ylabel("rows")
        ax.legend()
    return _save(fig, path)


def result_chart(df, plan, result, path):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    if plan["method"] == "compare_groups":
        g, y = plan["group"], plan["outcome"]
        data = [pd.to_numeric(df.loc[df[g].astype(str) == lvl, y], errors="coerce").dropna()
                for lvl in plan["levels"]]
        ax.boxplot(data, tick_labels=plan["levels"], showmeans=True)
        ax.set_ylabel(y)
        ax.set_title(f"{y} by {g} (triangle = mean, line = median)")
    elif plan["method"] == "trend":
        months = list(result["monthly"])
        means = [result["monthly"][m]["mean"] for m in months]
        x = np.arange(len(months))
        ax.plot(x, means, "o-", color="#2c5d8f", label="monthly mean")
        ax.plot(x, result["intercept"] + result["slope_per_month"] * x, "--", color="#c0392b",
                label=f"fit: {result['slope_per_month']:+.2f} per month")
        ax.set_xticks(x[::max(1, len(x) // 8)])
        ax.set_xticklabels(months[::max(1, len(x) // 8)], rotation=45)
        ax.set_ylabel(plan["outcome"])
        ax.set_title(f"Monthly average of {plan['outcome']}")
        ax.legend()
    else:
        x, y = plan["x"], plan["y"]
        d = df[[x, y]].apply(pd.to_numeric, errors="coerce").dropna()
        ax.scatter(d[x], d[y], s=12, alpha=0.5, color="#2c5d8f")
        slope, intercept = np.polyfit(d[x], d[y], 1)
        xs = np.linspace(d[x].min(), d[x].max(), 50)
        ax.plot(xs, intercept + slope * xs, color="#c0392b")
        ax.set_xlabel(x)
        ax.set_ylabel(y)
        ax.set_title(f"{y} against {x} ({result['primary']} r = {result['r']:.2f})")
    return _save(fig, path)
