"""Data-quality audit, cleaning log and exploratory charts for the Hillstrom test.

    python src/eda.py
Writes reports/cleaning_log.md and reports/figures/eda_*.png.
"""
from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import style

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"


def load(con) -> pd.DataFrame:
    return con.execute("SELECT * FROM hillstrom_customers ORDER BY customer_id").df()


def iqr_flags(x: pd.Series) -> pd.Series:
    q1, q3 = x.quantile([0.25, 0.75])
    return (x < q1 - 1.5 * (q3 - q1)) | (x > q3 + 1.5 * (q3 - q1))


def audit(con, d: pd.DataFrame) -> dict:
    raw = con.execute("SELECT * FROM raw_hillstrom").df()
    raw_iqr = iqr_flags(raw.history)
    z = (raw.history - raw.history.mean()) / raw.history.std()
    return {
        "rows": len(raw), "columns": raw.shape[1], "missing_cells": int(raw.isna().sum().sum()),
        "identical_rows": int(raw.duplicated().sum()),
        "typo_rows": int((raw.zip_code == "Surburban").sum()),
        "raw_iqr_outliers": int(raw_iqr.sum()), "raw_iqr_fence": float(raw.history[~raw_iqr].max()),
        "z3_outliers": int((z.abs() > 3).sum()), "log_iqr_outliers": int(d.spend_history_outlier.sum()),
        "skew_raw": float(raw.history.skew()), "skew_log": float(np.log(raw.history).skew()),
        "buyers": int(d.converted.sum()), "spend_max": float(d.spend.max()),
        "spend_p99_buyers": float(d.spend[d.converted].quantile(0.99)),
    }


def write_log(a: dict, path: Path) -> None:
    path.write_text(f"""# Cleaning log: Hillstrom email test

Raw file: {a['rows']:,} rows x {a['columns']} columns, {a['missing_cells']} missing cells. Every decision below is applied in `sql/models/01_hillstrom_customers.sql` and checked by the tests in `sql/tests/`.

| Issue found | Evidence | Decision | Why |
| --- | --- | --- | --- |
| No customer id | File has none | Assign `customer_id` from file order | Rows need a key for joins and tests |
| Identical rows | {a['identical_rows']:,} rows repeat another row exactly | **Keep** | Only 8 coarse attributes describe a customer, so different people collide; dropping them would bias the arms |
| Typo in area | {a['typo_rows']:,} rows say `Surburban` | Recode to `Suburban` | Category labels must be clean for reports |
| Skewed spend history | Skew {a['skew_raw']:.1f} on dollars, {a['skew_log']:.2f} after log | Add `log_spend_last_year` for models and clustering | Distance-based and linear models are dominated by a long tail |
| "Outliers" in spend history | IQR rule flags {a['raw_iqr_outliers']:,} customers above ${a['raw_iqr_fence']:,.0f}; z > 3 flags {a['z3_outliers']:,}; on the log scale IQR flags {a['log_iqr_outliers']} | **Keep, flag only** | They are real high-value customers, not errors; the "outliers" are an artefact of skew |
| Rare, heavy-tailed outcome | {a['buyers']} buyers out of {a['rows']:,}; spend up to ${a['spend_max']:,.0f} | Use visit as the main uplift target; test spend with bootstrap intervals | Too few buyers for stable models; spend means are sensitive to a few large orders |
| Redundant band column | Spend band always matches the dollar figure (test passes) | Keep both; models use the dollar figure | Band is useful for reporting only |
| Two binary product flags | `mens`/`womens` can both be 1; never both 0 | Combine into `bought_before` (mens, womens, both) | One readable column instead of two overlapping flags |
""", encoding="utf-8")


def rate_ci(s: pd.Series) -> tuple[float, float]:
    p, n = s.mean(), len(s)
    return p, 1.96 * np.sqrt(p * (1 - p) / n)


def charts(d: pd.DataFrame) -> None:
    style.apply()
    FIG.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].hist(d.spend_last_year, bins=60, color=style.ARM_COLORS["mens"])
    ax[0].set(title="Spend last year is heavily skewed", xlabel="Spend last year ($)", ylabel="Customers")
    ax[1].hist(d.log_spend_last_year, bins=60, color=style.ARM_COLORS["mens"])
    ax[1].set(title="A log transform makes it usable", xlabel="log(spend last year)")
    fig.savefig(FIG / "eda_spend_history_skew.png"); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    groups = [d.spend_last_year[d.arm == a] for a in style.ARMS]
    for i, (vals, logscale) in enumerate([(groups, False), ([np.log(g) for g in groups], True)]):
        b = ax[i].boxplot(vals, patch_artist=True, widths=0.5, showfliers=not logscale,
                          flierprops={"marker": ".", "markersize": 2, "alpha": 0.3, "markeredgecolor": style.QUIET},
                          medianprops={"color": style.INK})
        for patch, a in zip(b["boxes"], style.ARMS):
            patch.set(facecolor=style.ARM_COLORS[a], alpha=0.35, edgecolor=style.ARM_COLORS[a])
        ax[i].set_xticks([1, 2, 3], [style.ARM_LABELS[a] for a in style.ARMS])
    ax[0].set(title="Raw dollars: thousands of 'outliers'", ylabel="Spend last year ($)")
    ax[1].set(title="Log scale: the arms look alike", ylabel="log(spend last year)")
    fig.savefig(FIG / "eda_boxplot_spend_by_arm.png"); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for i, (col, title) in enumerate([("visited", "Visit rate"), ("converted", "Conversion rate")]):
        for j, a in enumerate(style.ARMS):
            p, h = rate_ci(d.loc[d.arm == a, col])
            ax[i].bar(j, p * 100, color=style.ARM_COLORS[a], width=0.6)
            ax[i].errorbar(j, p * 100, yerr=h * 100, color=style.INK, capsize=4, lw=1)
            ax[i].text(j, (p + h) * 100, f"{p:.2%}", ha="center", va="bottom", color=style.INK)
        ax[i].set_xticks(range(3), [style.ARM_LABELS[a] for a in style.ARMS])
        ax[i].set(title=f"{title} by arm (95% CI)", ylabel="%")
        ax[i].grid(axis="x", visible=False)
    fig.savefig(FIG / "eda_rates_by_arm.png"); plt.close(fig)

    buyers = d[d.converted]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    b = ax.boxplot([buyers.spend[buyers.arm == a] for a in style.ARMS], patch_artist=True, widths=0.5,
                   medianprops={"color": style.INK},
                   flierprops={"marker": ".", "markersize": 3, "markeredgecolor": style.QUIET})
    for patch, a in zip(b["boxes"], style.ARMS):
        patch.set(facecolor=style.ARM_COLORS[a], alpha=0.35, edgecolor=style.ARM_COLORS[a])
    ax.set_xticks([1, 2, 3], [f"{style.ARM_LABELS[a]}\n(n={(buyers.arm == a).sum()})" for a in style.ARMS])
    ax.set(title="Order value among buyers", ylabel="Spend ($)")
    fig.savefig(FIG / "eda_boxplot_order_value.png"); plt.close(fig)

    # Visit lift of each email over control, by customer group
    rows = []
    for dim in ["bought_before", "channel", "area", "new_customer"]:
        for level, g in d.groupby(dim):
            base = g.visited[g.arm == "control"].mean()
            rows.append({"group": f"{dim.replace('_', ' ')}: {level}",
                         "Men's email": (g.visited[g.arm == "mens"].mean() - base) * 100,
                         "Women's email": (g.visited[g.arm == "womens"].mean() - base) * 100})
    lift = pd.DataFrame(rows).set_index("group")
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    im = ax.imshow(lift.values, cmap="Blues", aspect="auto", vmin=0)
    ax.set_xticks(range(2), lift.columns); ax.set_yticks(range(len(lift)), lift.index)
    for (r, c), v in np.ndenumerate(lift.values):
        ax.text(c, r, f"+{v:.1f}", ha="center", va="center", color="white" if v > lift.values.max() * 0.6 else style.INK)
    ax.grid(False)
    ax.set_title("Visit lift over no email (percentage points)")
    fig.colorbar(im, ax=ax, shrink=0.7)
    fig.savefig(FIG / "eda_heatmap_visit_lift.png"); plt.close(fig)

    num = d.assign(emailed=d.emailed.astype(int), new_customer=d.new_customer.astype(int),
                   visited=d.visited.astype(int), converted=d.converted.astype(int))[
        ["months_since_purchase", "log_spend_last_year", "new_customer", "emailed", "visited", "converted", "spend"]]
    corr = num.corr()
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=40, ha="right"); ax.set_yticks(range(len(corr)), corr.index)
    for (r, c), v in np.ndenumerate(corr.values):
        ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=8, color=style.INK)
    ax.grid(False); ax.set_title("Correlations: features barely predict outcomes")
    fig.colorbar(im, ax=ax, shrink=0.7)
    fig.savefig(FIG / "eda_correlation.png"); plt.close(fig)


if __name__ == "__main__":
    con = duckdb.connect(str(ROOT / "data" / "campaign.duckdb"), read_only=True)
    d = load(con)
    a = audit(con, d)
    write_log(a, ROOT / "reports" / "cleaning_log.md")
    charts(d)
    print(a)
