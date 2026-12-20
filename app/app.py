"""Campaign planner: experiment results, segments and a who-to-email planner with a budget slider.

    streamlit run app/app.py
Reads the CSVs written by src/ab_test.py, src/segment.py and src/policy.py.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from policy import greedy, visit_based_profit  # noqa: E402

R = ROOT / "reports"
st.set_page_config(page_title="Email campaign planner", layout="wide")


@st.cache_data
def data():
    return (pd.read_csv(R / "ab_effects.csv"), pd.read_csv(R / "seg_effects.csv"),
            pd.read_csv(R / "policy_scores.csv"), pd.read_csv(R / "policy_assumptions.csv", index_col=0).iloc[:, 0])


eff, seg, scores, assume = data()
vpv = {"mens": assume["value_per_visit_mens"], "womens": assume["value_per_visit_womens"]}

st.title("Email campaign: did it work, and who should get the next one?")
st.caption("Hillstrom randomised email test, 64,000 customers. Profit figures use stated assumptions you can change.")

tab1, tab2, tab3 = st.tabs(["Experiment results", "Segments", "Targeting planner"])

with tab1:
    ctl = eff[eff.comparison.str.endswith("vs control")]
    cols = st.columns(3)
    for col, (metric, label, fmt) in zip(cols, [("visited", "Visit rate", "pp"), ("converted", "Conversion rate", "pp"),
                                                ("spend", "Spend per customer", "$")]):
        m = ctl[(ctl.metric == metric) & ctl.comparison.str.startswith("mens")].iloc[0]
        delta = f"+{m['diff'] * 100:.2f} pp" if fmt == "pp" else f"+${m['diff']:.2f}"
        value = f"{m.treatment:.2%}" if fmt == "pp" else f"${m.treatment:.2f}"
        col.metric(f"{label}, men's email", value, delta)
    st.image(str(R / "figures" / "ab_lift_forest.png"))
    show = eff.assign(**{"95% CI": eff.apply(lambda r: f"[{r.ci_low:.4f}, {r.ci_high:.4f}]", axis=1)})
    st.dataframe(show[["comparison", "metric", "treatment", "reference", "diff", "95% CI", "relative_lift", "p_holm"]],
                 hide_index=True, use_container_width=True)
    power = (R / "ab_results.md").read_text(encoding="utf-8").split("## 3. Power")[1].split("## 4")[0]
    st.markdown("**Power**" + power)

with tab2:
    st.image(str(R / "figures" / "seg_effects.png"))
    st.dataframe(seg.assign(**{c: seg[c] * 100 for c in ["visit_no_email", "mens_lift", "womens_lift"]})
                 [["segment", "customers", "visit_no_email", "mens_lift", "womens_lift"]]
                 .rename(columns={"visit_no_email": "visit % without email", "mens_lift": "men's email lift (pp)",
                                  "womens_lift": "women's email lift (pp)"}), hide_index=True, use_container_width=True)

with tab3:
    c1, c2, c3 = st.columns(3)
    budget = c1.slider("Share of customers you can email", 0, 100, 30, 5) / 100
    margin = c2.slider("Gross margin", 0.10, 0.60, float(assume["margin"]), 0.05)
    cost = c3.slider("Cost per email ($)", 0.00, 0.50, float(assume["email_cost"]), 0.01)
    profit = pd.DataFrame({f"profit_{a}": scores[f"uplift_{a}"] * vpv[a] * margin - cost for a in ["mens", "womens"]})
    n, b = len(scores), int(len(scores) * budget)
    rng = np.random.default_rng(0)
    rand = np.array(["control"] * n, dtype=object); rand[rng.choice(n, b, replace=False)] = "mens"
    plans = {"Uplift-optimised (only profitable emails)": greedy(profit, b, only_positive=True),
             "Uplift-optimised (use the full budget)": greedy(profit, b, only_positive=False),
             "Random, men's email": rand}
    rows = []
    for name, ch in plans.items():
        v = visit_based_profit(scores, ch, vpv, margin, cost)
        prop = scores.arm.value_counts(normalize=True)
        match_visits = sum(((ch == a) * ((scores.arm == a) / prop[a] - (scores.arm == "control") / prop["control"])
                            * scores.visited).to_numpy() for a in ["mens", "womens"])
        rows.append({"plan": name, "emails sent per 1,000": (ch != "control").mean() * 1000,
                     "extra visits per 1,000": match_visits.mean() * 1000, "extra profit per 1,000 ($)": v.mean() * 1000,
                     "men's / women's emails": f"{(ch == 'mens').sum()} / {(ch == 'womens').sum()}"})
    st.dataframe(pd.DataFrame(rows).round(1), hide_index=True, use_container_width=True)
    st.caption("Scored on 32,000 held-out customers with inverse propensity weighting: unbiased because the "
               "original emails were randomised. Profit = extra visits x spend per extra visit (from the experiment) "
               "x margin - email cost.")
