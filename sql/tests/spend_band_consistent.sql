-- The supplied spend band agrees with the dollar figure it summarises.
SELECT * FROM hillstrom_customers
WHERE spend_band <> CASE
    WHEN spend_last_year < 100 THEN '1) $0 - $100'
    WHEN spend_last_year < 200 THEN '2) $100 - $200'
    WHEN spend_last_year < 350 THEN '3) $200 - $350'
    WHEN spend_last_year < 500 THEN '4) $350 - $500'
    WHEN spend_last_year < 750 THEN '5) $500 - $750'
    WHEN spend_last_year < 1000 THEN '6) $750 - $1,000'
    ELSE '7) $1,000 +' END;
