-- Exactly one row per customer id.
SELECT customer_id FROM hillstrom_customers GROUP BY customer_id HAVING count(*) > 1;
