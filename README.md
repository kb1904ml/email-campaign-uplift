# Email Campaign Experiment & Uplift Targeting

**Did the campaign work, and who should get the next one?** An end-to-end analysis of a randomised email test of 64,000 customers: data cleaning, A/B testing, segmentation, uplift models, budget optimisation and a planner app, with the same uplift method run on 14 million users.

## Results at a glance

| Question | Answer |
| --- | --- |
| Did the men's email work? | **Yes.** Visits +7.7 pp (10.6% → 18.3%, +72%), conversion +0.68 pp (more than doubled), spend +$0.77 per customer. All significant after Holm correction |
| Did the women's email work? | Visits +4.5 pp, but about **$2 profit per 1,000 customers** (CI −$20 to +$25) and almost no effect on menswear-only buyers (+1.4 pp) |
| What should we do? | **Men's email to everyone:** about **$165 extra profit per 1,000 customers** (95% CI $129–201) at 30% margin, $0.10 per email |
| With a limited budget? | Ranking by the model gets **32% more extra visits than random** at 30% of the list (29 vs 22 per 1,000) |
| Does uplift modelling help? | **Where effects differ:** for the women's email the uplift model's Qini is **2.7× the response model's**. Where the effect is uniform (men's email) it adds nothing, an honest negative result |
| Does it scale? | On **13,979,592** Criteo users (trained in 3 minutes), the top 10% by predicted uplift show a **5.8× larger** effect than average and hold **over half of all extra visits** |
| Why not stop a test early? | Simulated A/A tests: peeking 20 times gives **25% false positives** instead of 5% |

Profit figures rest on stated assumptions (margin, email cost, spend per extra visit); visit figures do not.

## Data

| Dataset | Size | Role |
| --- | --- | --- |
| [Hillstrom email test](http://www.minethatdata.com/blog/2008/03/minethatdata-e-mail-analytics-and-data.html) (MineThatData, 2008) | 64,000 customers, 3 random arms: men's email, women's email, none | Main analysis |
| [Criteo uplift v2.1](https://huggingface.co/datasets/criteo/criteo-uplift) (AdKDD 2018) | 13,979,592 users, 85% randomly shown ads, 12 anonymised features | Uplift at scale |

The raw files are not in this repo (Criteo's licence is CC BY-NC-SA 4.0). `python src/make_sample.py` writes a synthetic file in the Hillstrom format so tests run without them.

## Method

```mermaid
flowchart LR
    A[Raw CSVs] --> B[DuckDB warehouse<br/>+ 5 SQL data tests]
    B --> C[Cleaning log<br/>+ EDA]
    C --> D[A/B analysis<br/>SRM, balance, CIs, Holm,<br/>power, peeking]
    C --> E[Segmentation<br/>scaling + K-means]
    C --> F[Uplift models<br/>S/T/X-learner, Qini]
    F --> G[Budget optimisation<br/>PuLP + IPW evaluation]
    D --> H[Decision memo]
    E --> I[Streamlit planner]
    G --> I
    G --> H
```

1. **Warehouse and tests** (`src/warehouse.py`, `sql/`): typed, renamed tables; tests for unique ids, valid values, spend only with a conversion, spend band consistent with dollars, Criteo funnel order.
2. **Cleaning** ([reports/cleaning_log.md](reports/cleaning_log.md)): a typo in 28,776 rows fixed; 6,562 identical rows **kept** (8 coarse attributes make collisions normal); 3,593 IQR "outliers" in spend history **kept and flagged**, since they are real big spenders and vanish on a log scale (skew 2.42 → −0.01).
3. **A/B analysis** ([reports/ab_results.md](reports/ab_results.md)): sample-ratio check, standardised mean differences, two-proportion z-tests, Welch t with bootstrap CIs for spend, Holm correction, power and minimum detectable effects, likelihood-ratio tests for differences by group, and an A/A peeking simulation.
4. **Segmentation** (`src/segment.py`): K-means on pre-email features. Without scaling, spend history alone drives 84% of the cluster separation; after log + standard scaling, 1%. k = 5 chosen by silhouette.
5. **Uplift models** (`src/uplift.py`): response model, S-learner, T-learner (LightGBM and logistic), X-learner and class transformation, scored by Qini on held-out customers over 5 random splits.
6. **Optimisation** (`src/policy.py`): expected profit per customer and email; a linear program (PuLP) picks at most one email per customer within the budget. Every policy is scored on held-out customers with inverse propensity weighting, which is unbiased because the emails were randomised.
7. **Scale** (`src/criteo_scale.py`): LightGBM T-learner on 9.8M training users, scored on 4.2M.

## Charts

| | |
| --- | --- |
| ![Lift](reports/figures/ab_lift_forest.png) | ![Segments](reports/figures/seg_effects.png) |
| ![Budget](reports/figures/policy_budget_curve.png) | ![Criteo](reports/figures/criteo_qini.png) |

## What I learned (the honest version)
- **Check for heterogeneity before building uplift models.** The men's email works about equally for everyone, so a plain response model ranks customers just as well.
- **Spend is too noisy to compare policies directly**: under 1% of customers buy. Valuing visits at the experiment's spend per extra visit gives usable intervals; the noisy direct estimate is kept in the outputs as a check.
- **"Outliers" depend on the scale.** The IQR rule flagged thousands of real customers on raw dollars and none on a log scale.
- **The women's email is not useless, just dominated.** It lifts visits, but the men's email lifts them more for every customer the model scores.

## Limitations
- One retailer, 2008, two weeks of outcomes; no unsubscribe or complaint guardrails in the data.
- Profit uses assumptions: 30% margin, $0.10 per email, and the test's average spend per extra visit for everyone.
- Criteo features are anonymised, so that part shows the method at scale, not business drivers.

## Run it

```bash
pip install -r requirements.txt
# put hillstrom.csv (and optionally criteo-uplift-v2.1.csv.gz) in data/raw/
python src/warehouse.py            # add --criteo for the 14M-row table
python src/eda.py
python src/ab_test.py
python src/segment.py
python src/uplift.py
python src/policy.py
python src/criteo_scale.py         # optional, about 3 minutes
streamlit run app/app.py
pytest -q
```

## Repository

| Path | Contents |
| --- | --- |
| `sql/models`, `sql/tests` | Warehouse tables and data tests |
| `src/` | One script per step, plus `style.py` for chart styling and `make_sample.py` for test data |
| `app/app.py` | Streamlit planner: results, segments, budget and cost sliders |
| `reports/` | Cleaning log, A/B results, decision memo, CSV outputs, figures |
| `tests/` | 11 tests: SQL tests on sample data, Qini by hand, learners on synthetic data, IPW, LP vs greedy, peeking |
