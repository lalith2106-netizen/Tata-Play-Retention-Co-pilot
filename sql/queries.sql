-- Tata Play Retention Co-pilot
-- Part A: SQL analysis queries
-- Run these queries against data/tataplay.db after Part A cleaning.
-- Expected tables: subscribers, recharges, plans.

-- Q1. Successful recharge revenue by plan.
-- Uses INNER JOIN because only matched subscribers and plans with successful
-- recharge records contribute to revenue.
SELECT
    p.plan_id,
    p.plan_name,
    ROUND(SUM(r.amount_inr), 2) AS total_revenue_inr,
    ROUND(AVG(r.amount_inr), 2) AS avg_recharge_inr,
    COUNT(DISTINCT r.subscriber_id) AS distinct_subscribers
FROM plans AS p
INNER JOIN subscribers AS s
    ON s.plan_id = p.plan_id
INNER JOIN recharges AS r
    ON r.subscriber_id = s.subscriber_id
WHERE r.status = 'success'
GROUP BY p.plan_id, p.plan_name
ORDER BY total_revenue_inr DESC;


-- Q2. Subscribers who have never made a successful recharge.
-- LEFT JOIN preserves every subscriber; NULL means no successful recharge match.
SELECT
    s.subscriber_id,
    s.tenure_months
FROM subscribers AS s
LEFT JOIN (
    SELECT DISTINCT subscriber_id
    FROM recharges
    WHERE status = 'success'
) AS successful
    ON successful.subscriber_id = s.subscriber_id
WHERE successful.subscriber_id IS NULL
ORDER BY s.subscriber_id;


-- Q3. Rank subscribers by successful recharge spend within each city.
-- RANK and DENSE_RANK show ties; ROW_NUMBER uses subscriber_id as a tie-breaker.
WITH subscriber_spend AS (
    SELECT
        s.subscriber_id,
        s.city,
        SUM(r.amount_inr) AS total_successful_spend
    FROM subscribers AS s
    INNER JOIN recharges AS r
        ON r.subscriber_id = s.subscriber_id
    WHERE r.status = 'success'
    GROUP BY s.subscriber_id, s.city
),
ranked_spend AS (
    SELECT
        subscriber_id,
        city,
        total_successful_spend,
        RANK() OVER (
            PARTITION BY city
            ORDER BY total_successful_spend DESC
        ) AS spend_rank,
        DENSE_RANK() OVER (
            PARTITION BY city
            ORDER BY total_successful_spend DESC
        ) AS dense_rank,
        ROW_NUMBER() OVER (
            PARTITION BY city
            ORDER BY total_successful_spend DESC, subscriber_id
        ) AS row_num
    FROM subscriber_spend
)
SELECT
    subscriber_id,
    city,
    total_successful_spend,
    spend_rank,
    dense_rank,
    row_num
FROM ranked_spend
ORDER BY city, spend_rank, subscriber_id;


-- Q4. Running total of successful recharges for subscriber TP00010.
SELECT
    recharge_id,
    subscriber_id,
    recharge_date,
    amount_inr,
    SUM(amount_inr) OVER (
        ORDER BY recharge_date, recharge_id
        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS running_total_inr
FROM recharges
WHERE subscriber_id = 'TP00010'
  AND status = 'success'
ORDER BY recharge_date, recharge_id;
