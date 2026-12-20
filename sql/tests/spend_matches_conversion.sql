-- Money is spent exactly when a customer converts, and only after a visit.
SELECT * FROM hillstrom_customers
WHERE (spend > 0) <> converted OR (converted AND NOT visited);
