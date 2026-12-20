"""Who gets which email? Budget optimisation, scored honestly on held-out customers.

1. Fit visit models per arm (no email, men's, women's) on half the customers: logistic T-learner,
   the best and simplest uplift model in src/uplift.py.
2. Value an incremental visit with the experiment's own numbers: extra spend / extra visits per arm.
3. Expected incremental profit per customer and email = uplift x value x margin - email cost.
4. Linear program (PuLP): at most one email per customer, at most B emails, maximise profit.
5. Score every policy on the other half with inverse propensity weighting (IPW): because arms
   were random (1/3 each), customers whose actual arm matches the policy's choice stand in, unbiased,
   for everyone the policy would treat that way.

    python src/policy.py
Assumptions (stated, changeable): 30% gross margin, $0.10 per email.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pulp
from sklearn.model_selection import train_test_split

import style
from ab_test import load
from uplift import FEATURES, logit

ROOT = Path(__file__).resolve().parents[1]
MARGIN, EMAIL_COST = 0.30, 0.10
ARMS = ["control", "mens", "womens"]
SEED = 11


def fit_arm_models(train: pd.DataFrame) -> dict:
    return {a: logit().fit(train.loc[train.arm == a, FEATURES].to_numpy(float), train.visited[train.arm == a])
            for a in ARMS}


def value_per_visit(train: pd.DataFrame) -> dict:
    """Extra spend per extra visit, per email, from the training half of the experiment."""
    c = train[train.arm == "control"]
    out = {}
    for a in ["mens", "womens"]:
        t = train[train.arm == a]
        out[a] = (t.spend.mean() - c.spend.mean()) / (t.visited.mean() - c.visited.mean())
    return out


def expected_profit(models: dict, vpv: dict, X: np.ndarray, margin=MARGIN, cost=EMAIL_COST) -> pd.DataFrame:
    p = {a: m.predict_proba(X)[:, 1] for a, m in models.items()}
    return pd.DataFrame({f"profit_{a}": (p[a] - p["control"]) * vpv[a] * margin - cost for a in ["mens", "womens"]}
                        | {f"uplift_{a}": p[a] - p["control"] for a in ["mens", "womens"]}
                        | {"p_visit_mens": p["mens"]})


def solve_lp(profit: pd.DataFrame, budget: int) -> np.ndarray:
    """Return the chosen arm per customer. x[i,a] in [0,1]; sum_a x[i,a] <= 1; sum x <= budget."""
    prob = pulp.LpProblem("email_targeting", pulp.LpMaximize)
    idx = range(len(profit))
    x = {(i, a): pulp.LpVariable(f"x_{i}_{a}", 0, 1) for i in idx for a in ["mens", "womens"]}
    pm, pw = profit.profit_mens.to_numpy(), profit.profit_womens.to_numpy()
    prob += pulp.lpSum(pm[i] * x[i, "mens"] + pw[i] * x[i, "womens"] for i in idx)
    for i in idx:
        prob += x[i, "mens"] + x[i, "womens"] <= 1
    prob += pulp.lpSum(x.values()) <= budget
    prob.solve(pulp.PULP_CBC_CMD(msg=False))
    assert pulp.LpStatus[prob.status] == "Optimal"
    choice = np.array(["control"] * len(profit), dtype=object)
    for i in idx:
        for a in ["mens", "womens"]:
            if x[i, a].value() > 0.5:
                choice[i] = a
    return choice


def greedy(profit: pd.DataFrame, budget: int, only_positive: bool = True) -> np.ndarray:
    """Same answer as the LP when every email costs the same: best email per customer, top-B by profit."""
    best = np.where(profit.profit_mens >= profit.profit_womens, "mens", "womens")
    gain = profit[["profit_mens", "profit_womens"]].max(axis=1).to_numpy()
    order = np.argsort(-gain, kind="stable")[:budget]
    if only_positive:
        order = order[gain[order] > 0]
    choice = np.array(["control"] * len(profit), dtype=object)
    choice[order] = best[order]
    return choice


def _per_customer(test: pd.DataFrame, choice: np.ndarray, margin=MARGIN, cost=EMAIL_COST) -> dict:
    """Per-customer IPW terms: (actual arm == policy arm) / P(actual arm) x outcome. Their mean is unbiased."""
    prop = test.arm.map(test.arm.value_counts(normalize=True)).to_numpy()
    match = (test.arm.to_numpy() == choice) / prop
    emailed = choice != "control"
    return {"visit_rate": match * test.visited.to_numpy(), "spend": match * test.spend.to_numpy(),
            "profit": match * (margin * test.spend.to_numpy() - cost * emailed), "emailed_share": emailed}


def ipw_value(test: pd.DataFrame, choice: np.ndarray, margin=MARGIN, cost=EMAIL_COST) -> dict:
    """Unbiased estimate of per-customer outcomes if the policy were applied to everyone in test."""
    return {k: float(v.mean()) for k, v in _per_customer(test, choice, margin, cost).items()}


def bootstrap(test, choice, base_choice, n=1000, seed=SEED) -> tuple[float, float]:
    """95% CI of incremental profit per customer vs the base policy (resampling customers)."""
    diff = _per_customer(test, choice)["profit"] - _per_customer(test, base_choice)["profit"]
    idx = np.random.default_rng(seed).integers(0, len(diff), (n, len(diff)))
    return tuple(np.percentile(diff[idx].mean(axis=1), [2.5, 97.5]))


def visit_based_profit(test: pd.DataFrame, choice: np.ndarray, vpv: dict, margin=MARGIN, cost=EMAIL_COST) -> np.ndarray:
    """Per-customer IPW incremental profit, valuing each incremental visit at the experiment's
    spend-per-visit. Unbiased in visits and far less noisy than raw spend (under 1% of customers buy)."""
    prop = test.arm.value_counts(normalize=True)
    arm, visit = test.arm.to_numpy(), test.visited.to_numpy()
    out = np.zeros(len(test))
    for a in ["mens", "womens"]:
        chosen = choice == a
        incr = ((arm == a) / prop[a] - (arm == "control") / prop["control"]) * visit
        out += chosen * (incr * vpv[a] * margin - cost)
    return out


def boot_ci(x: np.ndarray, n=1000, seed=SEED) -> tuple[float, float]:
    idx = np.random.default_rng(seed).integers(0, len(x), (n, len(x)))
    return tuple(np.percentile(x[idx].mean(axis=1), [2.5, 97.5]))


def policies(test: pd.DataFrame, profit: pd.DataFrame, frac: float, seed=SEED) -> dict:
    n, b = len(test), int(len(test) * frac)
    rng = np.random.default_rng(seed)
    rand = np.array(["control"] * n, dtype=object); rand[rng.choice(n, b, replace=False)] = "mens"
    resp = np.array(["control"] * n, dtype=object); resp[np.argsort(-profit.p_visit_mens.to_numpy())[:b]] = "mens"
    return {"Random, men's email": rand, "Response model, men's email": resp,
            "Uplift-optimised": greedy(profit, b, only_positive=False)}


def budget_curve(test, profit, vpv) -> pd.DataFrame:
    rows = []
    none = np.array(["control"] * len(test), dtype=object)
    base = ipw_value(test, none)
    for frac in np.round(np.arange(0.1, 1.01, 0.1), 2):
        for name, ch in policies(test, profit, frac).items():
            v = ipw_value(test, ch)
            rows.append({"budget_share": frac, "policy": name,
                         "incr_visits_per_1000": (v["visit_rate"] - base["visit_rate"]) * 1000,
                         "incr_profit_per_1000": visit_based_profit(test, ch, vpv).mean() * 1000})
    return pd.DataFrame(rows)


def chart(curve: pd.DataFrame, path: Path) -> None:
    style.apply()
    colors = {"Random, men's email": "#8c8c8c", "Response model, men's email": "#00b894",
              "Uplift-optimised": "#257de0"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, col, title in [(axes[0], "incr_visits_per_1000", "Extra visits per 1,000 customers"),
                           (axes[1], "incr_profit_per_1000", "Extra profit per 1,000 customers ($, from visits)")]:
        for name, g in curve.groupby("policy"):
            ax.plot(g.budget_share * 100, g[col], "o-", ms=3, lw=2.5 if "optimised" in name else 1.5,
                    color=colors[name], label=name)
        ax.axhline(0, color=style.QUIET, lw=1)
        ax.set(title=title, xlabel="Share of customers emailed (%)")
    axes[0].legend(fontsize=8)
    fig.suptitle("With a limited budget, uplift targeting beats random; with no limit, email everyone", x=0.01,
                 ha="left", fontsize=12, fontweight="bold", y=1.03)
    fig.savefig(path); plt.close(fig)


if __name__ == "__main__":
    d = load()
    train, test = train_test_split(d, test_size=0.5, random_state=SEED, stratify=d.arm)
    test = test.reset_index(drop=True)
    models, vpv = fit_arm_models(train), value_per_visit(train)
    profit = expected_profit(models, vpv, test[FEATURES].to_numpy(float))

    import time; t0 = time.time()
    half = len(test) // 2
    lp, gr = solve_lp(profit, half), greedy(profit, half, only_positive=False)
    print("value per incremental visit:", {k: round(v, 2) for k, v in vpv.items()},
          "| LP == greedy:", bool((lp == gr).all()), f"| LP {time.time() - t0:.0f}s")

    none = np.array(["control"] * len(test), dtype=object)
    everyone = {"Everyone gets men's email": np.array(["mens"] * len(test), dtype=object),
                "Everyone gets women's email": np.array(["womens"] * len(test), dtype=object),
                "Optimised, no budget limit": greedy(profit, len(test), only_positive=True)}
    rows = []
    for frac in [0.3, 0.5]:
        for name, ch in policies(test, profit, frac).items():
            rows.append((f"{name} ({frac:.0%} budget)", ch))
    rows += list(everyone.items())
    base = ipw_value(test, none)
    table = []
    for name, ch in rows:
        v = ipw_value(test, ch)
        lo, hi = bootstrap(test, ch, none)
        vb = visit_based_profit(test, ch, vpv)
        vlo, vhi = boot_ci(vb)
        table.append({"policy": name, "emailed": v["emailed_share"],
                      "incr_visits_per_1000": (v["visit_rate"] - base["visit_rate"]) * 1000,
                      "profit_per_1000_from_visits": vb.mean() * 1000, "visits_ci_low": vlo * 1000, "visits_ci_high": vhi * 1000,
                      "profit_per_1000_from_spend": (v["profit"] - base["profit"]) * 1000,
                      "spend_ci_low": lo * 1000, "spend_ci_high": hi * 1000})
    table = pd.DataFrame(table)
    curve = budget_curve(test, profit, vpv)
    out = ROOT / "reports"
    table.to_csv(out / "policy_comparison.csv", index=False)
    curve.to_csv(out / "policy_budget_curve.csv", index=False)
    chart(curve, out / "figures" / "policy_budget_curve.png")
    mix = pd.Series(everyone["Optimised, no budget limit"]).value_counts(normalize=True)
    test.assign(uplift_mens=profit.uplift_mens, uplift_womens=profit.uplift_womens,
                p_visit_mens=profit.p_visit_mens)[["customer_id", "arm", "visited", "spend", "uplift_mens",
                                                   "uplift_womens", "p_visit_mens"]].to_csv(out / "policy_scores.csv", index=False)
    women_better = float((profit.profit_womens > profit.profit_mens).mean())
    pd.Series({"value_per_visit_mens": vpv["mens"], "value_per_visit_womens": vpv["womens"], "margin": MARGIN,
               "email_cost": EMAIL_COST, "share_women_email_better": women_better}).to_csv(out / "policy_assumptions.csv")
    print(table.round(1).to_string(), "\nunlimited optimised mix:", mix.round(3).to_dict(),
          "| customers where women's email is predicted better:", round(women_better, 4))
