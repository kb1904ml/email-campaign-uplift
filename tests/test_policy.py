import numpy as np
import pandas as pd

from policy import greedy, ipw_value, solve_lp, visit_based_profit


def experiment(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    arm = rng.choice(["control", "mens", "womens"], n)
    visited = (rng.random(n) < np.select([arm == "mens", arm == "womens"], [0.18, 0.15], 0.10)).astype(int)
    spend = visited * rng.uniform(0, 10, n)
    return pd.DataFrame({"arm": arm, "visited": visited, "spend": spend})


def test_ipw_recovers_each_arm_mean():
    t = experiment()
    for a in ["control", "mens", "womens"]:
        v = ipw_value(t, np.array([a] * len(t), dtype=object))
        assert np.isclose(v["visit_rate"], t.visited[t.arm == a].mean())


def test_lp_matches_greedy_and_respects_budget():
    rng = np.random.default_rng(1)
    profit = pd.DataFrame({"profit_mens": rng.normal(size=200), "profit_womens": rng.normal(size=200)})
    lp, gr = solve_lp(profit, 50), greedy(profit, 50, only_positive=False)
    assert (lp == gr).all()
    assert (lp != "control").sum() == 50


def test_visit_profit_zero_when_nobody_emailed():
    t = experiment()
    none = np.array(["control"] * len(t), dtype=object)
    assert visit_based_profit(t, none, {"mens": 10, "womens": 8}).sum() == 0
