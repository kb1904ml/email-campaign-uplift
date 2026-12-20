"""Uplift models: who changes their behaviour BECAUSE of the email?

For each email (men's, women's) against no email, on the visit outcome:
  - response model : P(visit | emailed, x)        - the usual "who will respond" ranking
  - S-learner      : one model with the email as a feature
  - T-learner      : one model per arm, uplift = difference          (LightGBM and logistic)
  - X-learner      : T-learner refined with imputed individual effects
  - class transform: one classifier on a transformed label (valid because assignment is 50/50)
Scored on held-out customers with Qini curves, repeated over 5 random splits.

    python src/uplift.py
"""
from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import style
from ab_test import load

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ["months_since_purchase", "log_spend_last_year", "new_customer", "bought_mens", "bought_womens",
            "web", "phone", "urban", "rural"]
LGB = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=300, subsample=0.8,
           subsample_freq=1, colsample_bytree=0.8, verbose=-1)
SEEDS = [1, 2, 3, 4, 5]


def clf(seed):
    return lgb.LGBMClassifier(**LGB, random_state=seed)


def reg(seed):
    return lgb.LGBMRegressor(**LGB, random_state=seed)


def logit():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


# ---------- learners: each returns uplift scores for X_test ----------
def response_model(X, y, w, Xt, seed):
    return clf(seed).fit(X[w == 1], y[w == 1]).predict_proba(Xt)[:, 1]


def s_learner(X, y, w, Xt, seed):
    m = clf(seed).fit(np.column_stack([X, w]), y)
    return (m.predict_proba(np.column_stack([Xt, np.ones(len(Xt))]))[:, 1]
            - m.predict_proba(np.column_stack([Xt, np.zeros(len(Xt))]))[:, 1])


def t_learner(X, y, w, Xt, seed, make=None):
    make = make or (lambda: clf(seed))
    m1, m0 = make().fit(X[w == 1], y[w == 1]), make().fit(X[w == 0], y[w == 0])
    return m1.predict_proba(Xt)[:, 1] - m0.predict_proba(Xt)[:, 1]


def t_logistic(X, y, w, Xt, seed):
    return t_learner(X, y, w, Xt, seed, make=logit)


def x_learner(X, y, w, Xt, seed, propensity=0.5):
    m1, m0 = clf(seed).fit(X[w == 1], y[w == 1]), clf(seed).fit(X[w == 0], y[w == 0])
    d1 = y[w == 1] - m0.predict_proba(X[w == 1])[:, 1]   # treated: what they did minus what they'd have done
    d0 = m1.predict_proba(X[w == 0])[:, 1] - y[w == 0]   # control: what they'd have done minus what they did
    tau1, tau0 = reg(seed).fit(X[w == 1], d1), reg(seed).fit(X[w == 0], d0)
    return propensity * tau0.predict(Xt) + (1 - propensity) * tau1.predict(Xt)


def class_transform(X, y, w, Xt, seed):
    z = (y == w).astype(int)  # 1 if (emailed and visited) or (not emailed and not visited)
    return 2 * clf(seed).fit(X, z).predict_proba(Xt)[:, 1] - 1


LEARNERS = {"Response model": response_model, "S-learner": s_learner, "T-learner (LightGBM)": t_learner,
            "T-learner (logistic)": t_logistic, "X-learner": x_learner, "Class transformation": class_transform}


# ---------- evaluation ----------
def qini_curve(y: np.ndarray, w: np.ndarray, score: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Incremental visits gained when targeting the top-k customers by score, k = 0..n.
    qini(k) = Y_treated(k) - Y_control(k) * N_treated(k) / N_control(k)."""
    order = np.argsort(-score, kind="stable")
    y, w = y[order], w[order]
    nt, nc = np.cumsum(w), np.cumsum(1 - w)
    yt, yc = np.cumsum(y * w), np.cumsum(y * (1 - w))
    with np.errstate(divide="ignore", invalid="ignore"):
        q = yt - np.where(nc > 0, yc * nt / nc, 0.0)
    return np.r_[0, np.arange(1, len(y) + 1)], np.r_[0, q]


def qini_coefficient(y, w, score) -> float:
    """Area between the model's Qini curve and the random-targeting line, per customer."""
    k, q = qini_curve(y, w, score)
    random_line = k / k[-1] * q[-1]
    return float(np.trapezoid(q - random_line, k) / k[-1] ** 2)


def uplift_at(y, w, score, frac: float) -> float:
    """Observed visit lift (treated rate - control rate) among the top frac of customers by score."""
    top = np.argsort(-score, kind="stable")[: int(len(score) * frac)]
    yt, wt = y[top], w[top]
    return yt[wt == 1].mean() - yt[wt == 0].mean()


def run(d: pd.DataFrame, arm: str) -> tuple[pd.DataFrame, dict]:
    sub = d[d.arm.isin([arm, "control"])]
    X, y, w = sub[FEATURES].to_numpy(float), sub.visited.to_numpy(), (sub.arm == arm).to_numpy().astype(int)
    rows, curves = [], {}
    for seed in SEEDS:
        tr, te = train_test_split(np.arange(len(y)), test_size=0.4, random_state=seed, stratify=w * 2 + y)
        for name, fn in LEARNERS.items():
            s = fn(X[tr], y[tr], w[tr], X[te], seed)
            rows.append({"email": arm, "model": name, "seed": seed, "qini": qini_coefficient(y[te], w[te], s),
                         "uplift_top10": uplift_at(y[te], w[te], s, 0.1), "uplift_top30": uplift_at(y[te], w[te], s, 0.3),
                         "uplift_all": uplift_at(y[te], w[te], s, 1.0)})
            if seed == SEEDS[0]:
                curves[name] = qini_curve(y[te], w[te], s)
    return pd.DataFrame(rows), curves


def decile_table(d: pd.DataFrame, arm: str, learner=t_logistic, seed: int = 1) -> pd.DataFrame:
    """Observed lift per decile of predicted uplift on held-out customers: does the ranking hold up?"""
    sub = d[d.arm.isin([arm, "control"])]
    X, y, w = sub[FEATURES].to_numpy(float), sub.visited.to_numpy(), (sub.arm == arm).to_numpy().astype(int)
    tr, te = train_test_split(np.arange(len(y)), test_size=0.4, random_state=seed, stratify=w * 2 + y)
    s = learner(X[tr], y[tr], w[tr], X[te], seed)
    dec = pd.qcut(-s, 10, labels=False, duplicates="drop") + 1
    t = pd.DataFrame({"decile": dec, "y": y[te], "w": w[te], "pred": s})
    return t.groupby("decile").apply(lambda g: pd.Series({
        "predicted": g.pred.mean(), "observed": g.y[g.w == 1].mean() - g.y[g.w == 0].mean(),
        "customers": len(g)}), include_groups=False).reset_index()


def charts(curves: dict, deciles: dict, fig_dir: Path) -> None:
    style.apply()
    colors = {"Response model": "#8c8c8c", "S-learner": "#00b894", "T-learner (LightGBM)": "#257de0",
              "T-learner (logistic)": "#6a4ce2", "X-learner": "#f47230", "Class transformation": "#f2a600"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, arm in zip(axes, ["mens", "womens"]):
        for name, (k, q) in curves[arm].items():
            ax.plot(k / k[-1] * 100, q, color=colors[name], lw=2 if name != "Response model" else 1.5,
                    ls="--" if name == "Response model" else "-", label=name)
        k, q = curves[arm]["T-learner (LightGBM)"]
        ax.plot([0, 100], [0, q[-1]], color=style.INK, lw=1, ls=":", label="Random targeting")
        ax.set(title=f"Qini curves: {style.ARM_LABELS[arm]}", xlabel="Customers targeted (%)",
               ylabel="Incremental visits (held-out)")
    axes[1].legend(fontsize=8, loc="lower right")
    fig.savefig(fig_dir / "uplift_qini_curves.png"); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, arm in zip(axes, ["mens", "womens"]):
        t = deciles[arm]
        ax.bar(t.decile, t.observed * 100, color=style.ARM_COLORS[arm], width=0.7, label="Observed lift")
        ax.plot(t.decile, t.predicted * 100, "o-", color=style.INK, lw=1.5, ms=4, label="Predicted lift")
        ax.axhline(0, color=style.QUIET, lw=1)
        ax.set(title=f"{style.ARM_LABELS[arm]}: lift by predicted-uplift decile", xlabel="Decile (1 = highest predicted uplift)",
               ylabel="Visit lift (pp)")
        ax.set_xticks(range(1, 11)); ax.grid(axis="x", visible=False)
    axes[0].legend(fontsize=8)
    fig.savefig(fig_dir / "uplift_deciles.png"); plt.close(fig)


if __name__ == "__main__":
    d = load()
    results, curves, deciles = [], {}, {}
    for arm in ["mens", "womens"]:
        r, curves[arm] = run(d, arm)
        results.append(r)
        deciles[arm] = decile_table(d, arm)
    res = pd.concat(results)
    summary = res.groupby(["email", "model"]).agg(
        qini_mean=("qini", "mean"), qini_sd=("qini", "std"), uplift_top10=("uplift_top10", "mean"),
        uplift_top30=("uplift_top30", "mean"), uplift_all=("uplift_all", "mean")).reset_index()
    out = ROOT / "reports"
    res.to_csv(out / "uplift_runs.csv", index=False)
    summary.to_csv(out / "uplift_summary.csv", index=False)
    pd.concat([t.assign(email=a) for a, t in deciles.items()]).to_csv(out / "uplift_deciles.csv", index=False)
    charts(curves, deciles, out / "figures")
    print(summary.sort_values(["email", "qini_mean"], ascending=[True, False]).round(4).to_string())
    for a, t in deciles.items():
        print(a, "\n", t.round(4).to_string())
