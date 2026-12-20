-- Grain: one row per user in the Criteo ad experiment (about 14M rows).
-- f0..f11 are anonymised numeric features; treatment was randomised (85% treated).
CREATE OR REPLACE TABLE criteo AS
SELECT row_number() OVER () AS user_id,
       f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11,
       treatment = 1 AS treated, exposure = 1 AS exposed,
       visit = 1 AS visited, conversion = 1 AS converted
FROM raw_criteo;
