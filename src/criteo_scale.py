"""The same uplift method at scale: Criteo's randomised ad experiment (about 14M users).

85% of users were randomly eligible for ads (treatment). Outcome: site visit. Features f0..f11 are
anonymised, so this is a method-at-scale check, not a business story.

    python src/criteo_scale.py
"""
import time
from pathlib import Path

import duckdb
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import style
from uplift import qini_coefficient, qini_curve, uplift_at

ROOT = Path(__file__).resolve().parents[1]
FEATS = [f"f{i}" for i in range(12)]
PARAMS = dict(objective="binary", learning_rate=0.1, num_leaves=63, min_data_in_leaf=2000,
              feature_fraction=0.9, bagging_fraction=0.5, bagging_freq=1, verbose=-1, seed=3)
ROUNDS = 200


def load(con) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    df = con.execute(f"SELECT {', '.join(FEATS)}, treated::INT AS w, visited::INT AS y, "
                     "hash(user_id) % 10 < 7 AS train FROM criteo").df()
    X = df[FEATS].to_numpy(np.float32)
    return X, df.w.to_numpy(np.int8), df.y.to_numpy(np.int8), df.train.to_numpy()


def fit(X, y):
    return lgb.train(PARAMS, lgb.Dataset(X, y, free_raw_data=True), ROUNDS)


def ate(y, w) -> tuple[float, float]:
    p1, p0 = y[w == 1].mean(), y[w == 0].mean()
    se = np.sqrt(p1 * (1 - p1) / (w == 1).sum() + p0 * (1 - p0) / (w == 0).sum())
    return p1 - p0, 1.96 * se


if __name__ == "__main__":
    t0 = time.time()
    con = duckdb.connect(str(ROOT / "data" / "campaign.duckdb"), read_only=True)
    X, w, y, tr = load(con)
    effect, ci = ate(y, w)
    print(f"{len(y):,} users loaded in {time.time() - t0:.0f}s; treated share {w.mean():.3f}; "
          f"visit lift {effect * 100:.3f} pp +/- {ci * 100:.3f}", flush=True)
    m1 = fit(X[tr & (w == 1)], y[tr & (w == 1)]); print(f"treated model {time.time() - t0:.0f}s", flush=True)
    m0 = fit(X[tr & (w == 0)], y[tr & (w == 0)]); print(f"control model {time.time() - t0:.0f}s", flush=True)
    te = ~tr
    p1, p0 = m1.predict(X[te]), m0.predict(X[te])
    scores = {"T-learner uplift": p1 - p0, "Response model": p1,
              "Random": np.random.default_rng(3).random(te.sum())}
    rows = []
    for name, s in scores.items():
        rows.append({"model": name, "qini": qini_coefficient(y[te], w[te], s),
                     "uplift_top10": uplift_at(y[te], w[te], s, 0.1), "uplift_top30": uplift_at(y[te], w[te], s, 0.3),
                     "uplift_all": uplift_at(y[te], w[te], s, 1.0)})
    res = pd.DataFrame(rows)
    res.to_csv(ROOT / "reports" / "criteo_uplift.csv", index=False)
    pd.Series({"users": len(y), "train_users": int(tr.sum()), "test_users": int(te.sum()), "treated_share": w.mean(),
               "visit_rate_treated": y[w == 1].mean(), "visit_rate_control": y[w == 0].mean(),
               "ate_pp": effect * 100, "ate_ci_pp": ci * 100, "minutes": (time.time() - t0) / 60}
              ).to_csv(ROOT / "reports" / "criteo_summary.csv")

    style.apply()
    fig, ax = plt.subplots(figsize=(6.5, 4))
    colors = {"T-learner uplift": "#257de0", "Response model": "#00b894", "Random": "#8c8c8c"}
    for name, s in scores.items():
        k, q = qini_curve(y[te], w[te], s)
        step = max(1, len(k) // 2000)
        ax.plot(k[::step] / k[-1] * 100, q[::step] / 1000, color=colors[name], lw=2 if "uplift" in name else 1.5,
                ls=":" if name == "Random" else "-", label=name)
    ax.set(title=f"Criteo, {te.sum() / 1e6:.1f}M held-out users: uplift ranking vs response",
           xlabel="Users targeted (%)", ylabel="Incremental visits (thousands)")
    ax.legend()
    fig.savefig(ROOT / "reports" / "figures" / "criteo_qini.png"); plt.close(fig)
    print(res.round(4).to_string(), f"\ntotal {time.time() - t0:.0f}s")
