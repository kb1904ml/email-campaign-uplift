# A/B test results: Hillstrom email campaign

## 1. Randomisation checks
- **Sample ratio:** control 21,306, mens 21,307, womens 21,387; chi-square p = 0.90. No sample-ratio mismatch.
- **Balance:** largest |standardised mean difference| across 9 covariates = 0.014 (threshold 0.1). The arms are alike before the email.

## 2. Effects (Holm-adjusted p-values across all 9 tests)
| Comparison | Metric | Treatment | Reference | Difference [95% CI] | Relative lift | p (Holm) |
| --- | --- | --- | --- | --- | --- | --- |
| mens vs control | visited | 18.28% | 10.62% | +7.66 pp [7.00, 8.32] | +72% | 5.1e-111 |
| mens vs control | converted | 1.25% | 0.57% | +0.68 pp [0.50, 0.86] | +119% | 9.1e-13 |
| mens vs control | spend / customer | $1.423 | $0.653 | +$0.770 [0.485, 1.034] | +118% | 5.8e-07 |
| womens vs control | visited | 15.14% | 10.62% | +4.52 pp [3.89, 5.16] | +43% | 2.5e-43 |
| womens vs control | converted | 0.88% | 0.57% | +0.31 pp [0.15, 0.47] | +54% | 0.00063 |
| womens vs control | spend / customer | $1.077 | $0.653 | +$0.424 [0.173, 0.679] | +65% | 0.0023 |
| mens vs womens | visited | 18.28% | 15.14% | +3.14 pp [2.43, 3.84] | +21% | 2.7e-17 |
| mens vs womens | converted | 1.25% | 0.88% | +0.37 pp [0.17, 0.56] | +42% | 0.00063 |
| mens vs womens | spend / customer | $1.423 | $1.077 | +$0.345 [0.037, 0.658] | +32% | 0.03 |

## 3. Power
- 21,306 customers per arm. With 80% power at alpha 0.05 the test can detect a visit lift of **0.85 pp** (base 10.62%) and a conversion lift of **0.22 pp** (base 0.57%).
- Detecting a **10% relative** conversion lift would need about **285,959 customers per arm**: conversion is rare, so small effects on it need far larger tests.

## 4. Does the effect differ by customer group? (visit, likelihood-ratio test of arm x group)
| Group | LR statistic | df | p (Holm) |
| --- | --- | --- | --- |
| bought_before | 105.3 | 4 | 2.9e-21 |
| channel | 4.7 | 4 | 0.31 |
| area | 12.3 | 4 | 0.03 |
| new_customer | 18.1 | 2 | 0.00035 |

## 5. Why not to peek (simulated A/A test on real control customers)
Two fake arms with **no true difference**, checked 20 times as traffic arrives, 1,000 simulations:
- Stop at the first "significant" look: **25%** false positives.
- Look once at the planned end: **5%** (close to the intended 5%).

## Caveats
- No guardrail data (unsubscribes, complaints) is in the dataset; a real launch would track them.
- Spend is heavy-tailed and comes from very few buyers (under 1% of customers), so its CIs are wide.
