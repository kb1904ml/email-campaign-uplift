-- Every customer is in a known arm, with valid ranges and an area after the typo fix.
SELECT * FROM hillstrom_customers
WHERE arm IS NULL OR area NOT IN ('Urban', 'Suburban', 'Rural')
   OR channel NOT IN ('Web', 'Phone', 'Multichannel')
   OR months_since_purchase NOT BETWEEN 1 AND 12
   OR spend_last_year <= 0 OR spend < 0;
