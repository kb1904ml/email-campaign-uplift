"""Customer segmentation with K-means, and why scaling decides the answer.

Features describe the customer BEFORE the email (recency, spend, products, channel, area, tenure),
so segments are valid for every arm and the email effect can be measured inside each one.

    python src/segment.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import style
from ab_test import load

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ["months_since_purchase", "spend_last_year", "new_customer", "bought_mens", "bought_womens", "web", "phone"]
SEED = 7


def feature_matrix(d: pd.DataFrame, log_spend: bool) -> pd.DataFrame:
    X = d[FEATURES].astype(float).copy()
    if log_spend:
        X["spend_last_year"] = np.log(X.spend_last_year)
    return X


def scaler_comparison(d: pd.DataFrame, k: int = 4, sample: int = 15000) -> pd.DataFrame:
    """How much each feature drives the clusters under each preprocessing choice."""
    rows = []
    options = {"none (raw dollars)": (False, None), "standard": (False, StandardScaler()),
               "log + standard": (True, StandardScaler()), "log + min-max": (True, MinMaxScaler())}
    for name, (log_spend, scaler) in options.items():
        X = feature_matrix(d, log_spend)
        Z = X.to_numpy() if scaler is None else scaler.fit_transform(X)
        labels = KMeans(k, n_init=10, random_state=SEED).fit_predict(Z)
        # share of between-cluster variance explained by spend history: near 100% = spend alone decides
        means = pd.DataFrame(Z, columns=FEATURES).groupby(labels).mean()
        spread = (means.var() / pd.DataFrame(Z, columns=FEATURES).var()).fillna(0)
        idx = np.random.default_rng(SEED).choice(len(Z), sample, replace=False)
        rows.append({"preprocessing": name, "silhouette": silhouette_score(Z[idx], labels[idx]),
                     "spend_share_of_separation": spread["spend_last_year"] / spread.sum()})
    return pd.DataFrame(rows)


def choose_k(Z: np.ndarray, ks=range(2, 9), sample: int = 15000) -> pd.DataFrame:
    idx = np.random.default_rng(SEED).choice(len(Z), sample, replace=False)
    rows = []
    for k in ks:
        km = KMeans(k, n_init=10, random_state=SEED).fit(Z)
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": silhouette_score(Z[idx], km.labels_[idx])})
    return pd.DataFrame(rows)


def name_segment(p: pd.Series) -> str:
    """Readable name from the cluster's average profile, so names follow the data."""
    product = ("menswear" if p.bought_mens > 0.8 and p.bought_womens < 0.2 else
               "womenswear" if p.bought_womens > 0.8 and p.bought_mens < 0.2 else "both lines")
    channel = "web" if p.web > 0.6 else "phone" if p.phone > 0.6 else "mixed channel"
    tenure = ", new" if p.new_customer > 0.7 else ", established" if p.new_customer < 0.3 else ""
    value = ", high spend" if p.spend_last_year > 300 else ""
    return f"{product}, {channel}{tenure}{value}"


def segment_effects(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for seg, g in d.groupby("segment"):
        c = g[g.arm == "control"]
        row = {"segment": seg, "customers": len(g), "share": len(g) / len(d),
               "visit_no_email": c.visited.mean()}
        for arm in ["mens", "womens"]:
            t = g[g.arm == arm]
            diff = t.visited.mean() - c.visited.mean()
            se = np.sqrt(t.visited.var() / len(t) + c.visited.var() / len(c))
            row |= {f"{arm}_lift": diff, f"{arm}_ci": 1.96 * se,
                    f"{arm}_spend_lift": t.spend.mean() - c.spend.mean()}
        rows.append(row)
    return pd.DataFrame(rows).sort_values("mens_lift", ascending=False)


def charts(kpick: pd.DataFrame, Z: np.ndarray, d: pd.DataFrame, eff: pd.DataFrame, fig_dir: Path) -> None:
    style.apply()
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    ax[0].plot(kpick.k, kpick.inertia, "o-", color=style.ARM_COLORS["mens"], lw=2)
    ax[0].set(title="Elbow: within-cluster spread", xlabel="Number of segments (k)", ylabel="Inertia")
    ax[1].plot(kpick.k, kpick.silhouette, "o-", color=style.ARM_COLORS["womens"], lw=2)
    ax[1].set(title="Silhouette: how well separated", xlabel="Number of segments (k)", ylabel="Silhouette")
    fig.savefig(fig_dir / "seg_choose_k.png"); plt.close(fig)

    pcs = PCA(2, random_state=SEED).fit_transform(Z)
    idx = np.random.default_rng(SEED).choice(len(Z), 6000, replace=False)
    segs = sorted(d.segment.unique())
    palette = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
    fig, ax = plt.subplots(figsize=(7, 4.6))
    for s, col in zip(segs, palette):
        m = (d.segment.to_numpy()[idx] == s)
        ax.scatter(pcs[idx][m, 0], pcs[idx][m, 1], s=6, alpha=0.5, color=col, label=s)
    ax.set(title="Segments on the first two principal components", xlabel="PC1", ylabel="PC2")
    ax.legend(markerscale=3, fontsize=8, loc="upper left", bbox_to_anchor=(1, 1))
    fig.savefig(fig_dir / "seg_pca.png"); plt.close(fig)

    e = eff.reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 0.6 * len(e) + 1.2))
    for i, r in e.iterrows():
        for arm, off in [("mens", -0.15), ("womens", 0.15)]:
            ax.errorbar(r[f"{arm}_lift"] * 100, i + off, xerr=r[f"{arm}_ci"] * 100, fmt="o", ms=6, capsize=3,
                        color=style.ARM_COLORS[arm], label=style.ARM_LABELS[arm] if i == 0 else None)
    ax.axvline(0, color=style.QUIET, lw=1, ls="--")
    ax.set_yticks(range(len(e)), [f"{s}  ({c:,})" for s, c in zip(e.segment, e.customers)])
    ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    ax.set(title="Visit lift by segment: the women's email misses menswear buyers", xlabel="Visit lift vs no email (pp, 95% CI)")
    ax.legend(loc="lower right")
    fig.savefig(fig_dir / "seg_effects.png"); plt.close(fig)


if __name__ == "__main__":
    d = load()
    comp = scaler_comparison(d)
    X = feature_matrix(d, log_spend=True)
    Z = StandardScaler().fit_transform(X)
    kpick = choose_k(Z)
    k = int(kpick.loc[kpick.silhouette.idxmax(), "k"])
    km = KMeans(k, n_init=20, random_state=SEED).fit(Z)
    d["cluster"] = km.labels_
    profile = d.groupby("cluster")[FEATURES].mean()
    names = profile.apply(name_segment, axis=1)
    assert not names.duplicated().any(), f"two segments share a name: {names.tolist()}"
    d["segment"] = d.cluster.map(names)
    eff = segment_effects(d)
    out = ROOT / "reports"
    comp.to_csv(out / "seg_scaler_comparison.csv", index=False)
    kpick.to_csv(out / "seg_choose_k.csv", index=False)
    profile.assign(segment=names, customers=d.cluster.value_counts().sort_index()).to_csv(out / "seg_profiles.csv")
    eff.to_csv(out / "seg_effects.csv", index=False)
    d[["customer_id", "segment"]].to_csv(out / "customer_segments.csv", index=False)
    charts(kpick, Z, d, eff, out / "figures")
    print(comp.round(3).to_string(), "\n", kpick.round(3).to_string(), "\n",
          profile.assign(segment=names).round(2).to_string(), "\n", eff.round(4).to_string())
