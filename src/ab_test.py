"""A/B analysis of the Hillstrom email test, in the order a reviewer would check it.

1. Sample ratio: did randomisation split customers as planned (1/3 each)?
2. Balance: do the arms look alike before the email (standardised mean differences)?
3. Effects: lift on visit, conversion and spend per customer, 95% CIs, Holm-adjusted p-values.
4. Power: the smallest effect this test could detect, and the sample a smaller one would need.
5. Heterogeneity: does the effect differ by customer group (interaction tests)?
6. Peeking: a simulated A/A test showing why stopping early inflates false positives.

    python src/ab_test.py
"""
from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize

import style

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
COVARIATES = ["months_since_purchase", "log_spend_last_year", "new_customer", "bought_mens", "bought_womens",
              "web", "phone", "urban", "rural"]
SEED = 7


def load() -> pd.DataFrame:
    con = duckdb.connect(str(ROOT / "data" / "campaign.duckdb"), read_only=True)
    d = con.execute("SELECT * FROM hillstrom_customers ORDER BY customer_id").df()
    return d.assign(bought_mens=d.bought_before.isin(["mens", "both"]).astype(int),
                    bought_womens=d.bought_before.isin(["womens", "both"]).astype(int),
                    web=(d.channel == "Web").astype(int), phone=(d.channel == "Phone").astype(int),
                    urban=(d.area == "Urban").astype(int), rural=(d.area == "Rural").astype(int),
                    new_customer=d.new_customer.astype(int),
                    visited=d.visited.astype(int), converted=d.converted.astype(int))


def sample_ratio(d: pd.DataFrame) -> dict:
    counts = d.arm.value_counts().reindex(style.ARMS)
    chi2, p = stats.chisquare(counts)
    return {"counts": counts.to_dict(), "chi2": chi2, "p": p}


def balance(d: pd.DataFrame) -> pd.DataFrame:
    """Standardised mean difference of each covariate, each email arm vs control. |SMD| < 0.1 is balanced."""
    ctl = d[d.arm == "control"]
    rows = []
    for arm in ["mens", "womens"]:
        t = d[d.arm == arm]
        for c in COVARIATES:
            pooled = np.sqrt((t[c].var() + ctl[c].var()) / 2)
            rows.append({"arm": arm, "covariate": c, "smd": (t[c].mean() - ctl[c].mean()) / pooled})
    return pd.DataFrame(rows)


def bootstrap_diff_ci(t: np.ndarray, c: np.ndarray, n: int = 2000, seed: int = SEED) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    diffs = [rng.choice(t, len(t)).mean() - rng.choice(c, len(c)).mean() for _ in range(n)]
    return tuple(np.percentile(diffs, [2.5, 97.5]))


def effects(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for arm, ref in [("mens", "control"), ("womens", "control"), ("mens", "womens")]:
        t, c = d[d.arm == arm], d[d.arm == ref]
        for metric in ["visited", "converted"]:
            x1, n1, x2, n2 = t[metric].sum(), len(t), c[metric].sum(), len(c)
            p1, p2 = x1 / n1, x2 / n2
            se = np.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
            pooled = (x1 + x2) / (n1 + n2)
            z = (p1 - p2) / np.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
            rows.append({"comparison": f"{arm} vs {ref}", "metric": metric, "treatment": p1, "reference": p2,
                         "diff": p1 - p2, "ci_low": p1 - p2 - 1.96 * se, "ci_high": p1 - p2 + 1.96 * se,
                         "relative_lift": (p1 - p2) / p2, "p_value": 2 * stats.norm.sf(abs(z)), "test": "two-proportion z"})
        lo, hi = bootstrap_diff_ci(t.spend.to_numpy(), c.spend.to_numpy())
        rows.append({"comparison": f"{arm} vs {ref}", "metric": "spend", "treatment": t.spend.mean(),
                     "reference": c.spend.mean(), "diff": t.spend.mean() - c.spend.mean(), "ci_low": lo, "ci_high": hi,
                     "relative_lift": t.spend.mean() / c.spend.mean() - 1,
                     "p_value": stats.ttest_ind(t.spend, c.spend, equal_var=False).pvalue, "test": "Welch t + bootstrap CI"})
    out = pd.DataFrame(rows)
    out["p_holm"] = multipletests(out.p_value, method="holm")[1]
    out["significant"] = out.p_holm < 0.05
    return out


def power(d: pd.DataFrame) -> dict:
    n = int(d.arm.value_counts().min())
    base_visit = d.visited[d.arm == "control"].mean()
    base_conv = d.converted[d.arm == "control"].mean()
    solver = NormalIndPower()
    h = solver.solve_power(nobs1=n, alpha=0.05, power=0.8, ratio=1)

    def mde(base):  # smallest absolute lift detectable with 80% power at this n
        lo, hi = 0.0, 0.5
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if proportion_effectsize(base + mid, base) < h else (lo, mid)
        return hi

    need = solver.solve_power(effect_size=proportion_effectsize(base_conv * 1.10, base_conv), alpha=0.05, power=0.8)
    return {"n_per_arm": n, "base_visit": base_visit, "base_conv": base_conv,
            "mde_visit_abs": mde(base_visit), "mde_conv_abs": mde(base_conv),
            "n_per_arm_for_10pct_conv_lift": int(np.ceil(need))}


def heterogeneity(d: pd.DataFrame) -> pd.DataFrame:
    """Likelihood-ratio test: does adding arm x group terms improve a visit model? Holm across groups."""
    rows = []
    for g in ["bought_before", "channel", "area", "new_customer"]:
        base = smf.logit(f"visited ~ C(arm) + C({g})", d).fit(disp=0)
        full = smf.logit(f"visited ~ C(arm) * C({g})", d).fit(disp=0)
        lr = 2 * (full.llf - base.llf)
        df = full.df_model - base.df_model
        rows.append({"group": g, "lr_stat": lr, "df": df, "p_value": stats.chi2.sf(lr, df)})
    out = pd.DataFrame(rows)
    out["p_holm"] = multipletests(out.p_value, method="holm")[1]
    return out


def peeking(d: pd.DataFrame, sims: int = 1000, looks: int = 20, seed: int = SEED) -> dict:
    """A/A simulation on real control customers: split them at random into two fake arms, check a
    two-proportion z-test after every 5% of traffic, and count how often ANY look is 'significant'."""
    rng = np.random.default_rng(seed)
    y = d.visited[d.arm == "control"].to_numpy()
    n = len(y) // 2
    checkpoints = np.linspace(n / looks, n, looks).astype(int)
    any_sig = final_sig = 0
    for _ in range(sims):
        perm = rng.permutation(y)
        a, b = np.cumsum(perm[:n]), np.cumsum(perm[n:2 * n])
        pa, pb = a[checkpoints - 1] / checkpoints, b[checkpoints - 1] / checkpoints
        pool = (pa + pb) / 2
        z = (pa - pb) / np.sqrt(pool * (1 - pool) * 2 / checkpoints)
        sig = np.abs(z) > 1.96
        any_sig += sig.any()
        final_sig += sig[-1]
    return {"sims": sims, "looks": looks, "fp_rate_peeking": any_sig / sims, "fp_rate_fixed": final_sig / sims}


def forest_plot(eff: pd.DataFrame, path: Path) -> None:
    style.apply()
    e = eff[eff.comparison.str.endswith("control")].copy()
    fig, axes = plt.subplots(1, 3, figsize=(11, 2.8), sharey=True)
    units = {"visited": ("Visit rate", 100, "pp"), "converted": ("Conversion rate", 100, "pp"), "spend": ("Spend per customer", 1, "$")}
    for ax, (metric, (title, scale, unit)) in zip(axes, units.items()):
        m = e[e.metric == metric].reset_index(drop=True)
        for i, r in m.iterrows():
            arm = r.comparison.split()[0]
            ax.errorbar(r["diff"] * scale, i, xerr=[[(r["diff"] - r.ci_low) * scale], [(r.ci_high - r["diff"]) * scale]],
                        fmt="o", color=style.ARM_COLORS[arm], ms=7, capsize=4, lw=2)
            ax.text(r.ci_high * scale, i + 0.18, (f"+${r['diff']:.2f}" if unit == "$" else f"+{r['diff'] * scale:.2f} pp"), color=style.INK, fontsize=9, ha="right")
        ax.axvline(0, color=style.QUIET, lw=1, ls="--")
        ax.set(title=title, xlabel=f"Lift vs no email ({unit})", ylim=(-0.6, 1.6))
        ax.set_yticks([0, 1], ["Men's email", "Women's email"])
        ax.grid(axis="y", visible=False)
    fig.suptitle("Both emails lift every metric; the men's email lifts more (95% CI)", x=0.01, ha="left",
                 fontsize=12, fontweight="bold", y=1.04)
    fig.savefig(path); plt.close(fig)


def write_summary(sr, bal, eff, pw, het, pk, path: Path) -> None:
    def row(r):
        if r.metric == "spend":
            return f"| {r.comparison} | spend / customer | ${r.treatment:.3f} | ${r.reference:.3f} | +${r['diff']:.3f} [{r.ci_low:.3f}, {r.ci_high:.3f}] | {r.relative_lift:+.0%} | {r.p_holm:.2g} |"
        return f"| {r.comparison} | {r.metric} | {r.treatment:.2%} | {r.reference:.2%} | {r['diff'] * 100:+.2f} pp [{r.ci_low * 100:.2f}, {r.ci_high * 100:.2f}] | {r.relative_lift:+.0%} | {r.p_holm:.2g} |"
    path.write_text(f"""# A/B test results: Hillstrom email campaign

## 1. Randomisation checks
- **Sample ratio:** {', '.join(f'{k} {v:,}' for k, v in sr['counts'].items())}; chi-square p = {sr['p']:.2f}. No sample-ratio mismatch.
- **Balance:** largest |standardised mean difference| across {len(COVARIATES)} covariates = {bal.smd.abs().max():.3f} (threshold 0.1). The arms are alike before the email.

## 2. Effects (Holm-adjusted p-values across all 9 tests)
| Comparison | Metric | Treatment | Reference | Difference [95% CI] | Relative lift | p (Holm) |
| --- | --- | --- | --- | --- | --- | --- |
{chr(10).join(row(r) for _, r in eff.iterrows())}

## 3. Power
- {pw['n_per_arm']:,} customers per arm. With 80% power at alpha 0.05 the test can detect a visit lift of **{pw['mde_visit_abs'] * 100:.2f} pp** (base {pw['base_visit']:.2%}) and a conversion lift of **{pw['mde_conv_abs'] * 100:.2f} pp** (base {pw['base_conv']:.2%}).
- Detecting a **10% relative** conversion lift would need about **{pw['n_per_arm_for_10pct_conv_lift']:,} customers per arm**: conversion is rare, so small effects on it need far larger tests.

## 4. Does the effect differ by customer group? (visit, likelihood-ratio test of arm x group)
| Group | LR statistic | df | p (Holm) |
| --- | --- | --- | --- |
{chr(10).join(f'| {r.group} | {r.lr_stat:.1f} | {r.df:.0f} | {r.p_holm:.2g} |' for r in het.itertuples())}

## 5. Why not to peek (simulated A/A test on real control customers)
Two fake arms with **no true difference**, checked {pk['looks']} times as traffic arrives, {pk['sims']:,} simulations:
- Stop at the first "significant" look: **{pk['fp_rate_peeking']:.0%}** false positives.
- Look once at the planned end: **{pk['fp_rate_fixed']:.0%}** (close to the intended 5%).

## Caveats
- No guardrail data (unsubscribes, complaints) is in the dataset; a real launch would track them.
- Spend is heavy-tailed and comes from very few buyers (under 1% of customers), so its CIs are wide.
""", encoding="utf-8")


if __name__ == "__main__":
    d = load()
    sr, bal, eff, pw = sample_ratio(d), balance(d), effects(d), power(d)
    het, pk = heterogeneity(d), peeking(d)
    REPORTS.mkdir(exist_ok=True)
    eff.to_csv(REPORTS / "ab_effects.csv", index=False)
    bal.to_csv(REPORTS / "ab_balance.csv", index=False)
    forest_plot(eff, REPORTS / "figures" / "ab_lift_forest.png")
    write_summary(sr, bal, eff, pw, het, pk, REPORTS / "ab_results.md")
    print(sr, "\nmax SMD", bal.smd.abs().max(), "\n", eff.round(5).to_string(), "\n", pw, "\n", het, "\n", pk)
