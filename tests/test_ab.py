import numpy as np
import pandas as pd

from ab_test import effects, peeking, sample_ratio


def fake(n=30000, seed=0):
    rng = np.random.default_rng(seed)
    arm = rng.choice(["control", "mens", "womens"], n)
    visited = (rng.random(n) < np.select([arm == "mens", arm == "womens"], [0.18, 0.10], 0.10)).astype(int)
    converted = (visited & (rng.random(n) < 0.07)).astype(int)
    return pd.DataFrame({"arm": arm, "visited": visited, "converted": converted,
                         "spend": converted * rng.uniform(30, 300, n)})


def test_detects_real_effect_and_not_null_effect():
    e = effects(fake()).set_index(["comparison", "metric"])
    assert e.loc[("mens vs control", "visited"), "significant"]
    assert not e.loc[("womens vs control", "visited"), "significant"]  # no true effect built in
    lo, hi = e.loc[("mens vs control", "visited"), ["ci_low", "ci_high"]]
    assert lo < 0.08 < hi


def test_sample_ratio_ok_for_balanced_split():
    assert sample_ratio(fake())["p"] > 0.01


def test_peeking_inflates_false_positives():
    d = fake(20000)
    r = peeking(d, sims=300, looks=10)
    assert r["fp_rate_peeking"] > 2 * r["fp_rate_fixed"]
