-- Criteo: no missing features, and outcomes only follow the funnel (visit before conversion).
SELECT * FROM criteo
WHERE f0 IS NULL OR f11 IS NULL OR treated IS NULL OR (converted AND NOT visited)
   OR (exposed AND NOT treated);
