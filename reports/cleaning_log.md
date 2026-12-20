# Cleaning log: Hillstrom email test

Raw file: 64,000 rows x 12 columns, 0 missing cells. Every decision below is applied in `sql/models/01_hillstrom_customers.sql` and checked by the tests in `sql/tests/`.

| Issue found | Evidence | Decision | Why |
| --- | --- | --- | --- |
| No customer id | File has none | Assign `customer_id` from file order | Rows need a key for joins and tests |
| Identical rows | 6,562 rows repeat another row exactly | **Keep** | Only 8 coarse attributes describe a customer, so different people collide; dropping them would bias the arms |
| Typo in area | 28,776 rows say `Surburban` | Recode to `Suburban` | Category labels must be clean for reports |
| Skewed spend history | Skew 2.4 on dollars, -0.01 after log | Add `log_spend_last_year` for models and clustering | Distance-based and linear models are dominated by a long tail |
| "Outliers" in spend history | IQR rule flags 3,593 customers above $717; z > 3 flags 1,271; on the log scale IQR flags 0 | **Keep, flag only** | They are real high-value customers, not errors; the "outliers" are an artefact of skew |
| Rare, heavy-tailed outcome | 578 buyers out of 64,000; spend up to $499 | Use visit as the main uplift target; test spend with bootstrap intervals | Too few buyers for stable models; spend means are sensitive to a few large orders |
| Redundant band column | Spend band always matches the dollar figure (test passes) | Keep both; models use the dollar figure | Band is useful for reporting only |
| Two binary product flags | `mens`/`womens` can both be 1; never both 0 | Combine into `bought_before` (mens, womens, both) | One readable column instead of two overlapping flags |
