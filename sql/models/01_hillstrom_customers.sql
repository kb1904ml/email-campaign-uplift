-- Grain: one row per customer in the Hillstrom email test (64,000 rows).
-- The file has no customer id, so file order gives one. Identical rows are kept:
-- with only 8 coarse attributes, two different customers can look the same.
CREATE OR REPLACE TABLE hillstrom_customers AS
WITH src AS (
    SELECT row_number() OVER () AS customer_id, * FROM raw_hillstrom
),
bounds AS (  -- IQR fence on log spend history, used only to flag, never to drop
    SELECT quantile_cont(ln(history), 0.25) AS q1, quantile_cont(ln(history), 0.75) AS q3 FROM src
)
SELECT
    customer_id,
    CASE segment WHEN 'Mens E-Mail' THEN 'mens' WHEN 'Womens E-Mail' THEN 'womens'
                 WHEN 'No E-Mail' THEN 'control' END                  AS arm,
    segment <> 'No E-Mail'                                            AS emailed,
    recency                                                           AS months_since_purchase,
    history                                                           AS spend_last_year,
    ln(history)                                                       AS log_spend_last_year,
    history_segment                                                   AS spend_band,
    CASE WHEN mens = 1 AND womens = 1 THEN 'both'
         WHEN mens = 1 THEN 'mens' ELSE 'womens' END                  AS bought_before,
    CASE zip_code WHEN 'Surburban' THEN 'Suburban' ELSE zip_code END  AS area,
    newbie = 1                                                        AS new_customer,
    channel,
    visit = 1                                                         AS visited,
    conversion = 1                                                    AS converted,
    spend,
    ln(history) > q3 + 1.5 * (q3 - q1)
      OR ln(history) < q1 - 1.5 * (q3 - q1)                           AS spend_history_outlier
FROM src, bounds;
