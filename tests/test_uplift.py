import numpy as np
import pytest

from uplift import qini_coefficient, qini_curve, t_logistic, uplift_at


def test_qini_curve_by_hand():
    # 4 customers ranked by score: treated-visit, control-no, treated-no, control-visit
    y = np.array([1, 0, 0, 1]); w = np.array([1, 0, 1, 0]); s = np.array([4, 3, 2, 1])
    k, q = qini_curve(y, w, s)
    # after 2: Yt=1, Yc=0 -> 1 ; after 4: Yt=1, Yc=1, Nt/Nc=1 -> 0
    assert k.tolist() == [0, 1, 2, 3, 4]
    assert q[2] == pytest.approx(1.0) and q[4] == pytest.approx(0.0)


def synthetic(n=20000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 2))
    w = rng.integers(0, 2, n)
    effect = np.where(x[:, 0] > 0, 0.15, 0.0)  # only half the customers respond to the email
    y = (rng.random(n) < 0.1 + w * effect).astype(int)
    return x, y, w, effect


def test_good_ranking_beats_reversed():
    x, y, w, effect = synthetic()
    assert qini_coefficient(y, w, effect) > 0 > qini_coefficient(y, w, -effect)
    assert uplift_at(y, w, effect, 0.5) > uplift_at(y, w, -effect, 0.5)


def test_t_learner_finds_the_responders():
    x, y, w, effect = synthetic()
    tr = np.arange(len(y)) < 12000
    s = t_logistic(x[tr], y[tr], w[tr], x[~tr], seed=0)
    assert np.corrcoef(s, effect[~tr])[0, 1] > 0.5
    assert qini_coefficient(y[~tr], w[~tr], s) > 0
