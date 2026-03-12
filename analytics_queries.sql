-- ============================================================
-- SmartCart Intelligence — SQL Analytics Queries
-- ============================================================

-- Q1. Monthly revenue trend
SELECT year, month,
       ROUND(SUM(revenue),2)        AS revenue,
       COUNT(order_id)              AS orders,
       ROUND(AVG(revenue),2)        AS avg_order_value
FROM orders GROUP BY year, month ORDER BY year, month;

-- Q2. Category performance with ratings
SELECT category,
       ROUND(SUM(revenue),2)        AS revenue,
       COUNT(*)                     AS orders,
       ROUND(AVG(rating),2)         AS avg_rating,
       ROUND(AVG(discount)*100,1)   AS avg_discount_pct
FROM orders GROUP BY category ORDER BY revenue DESC;

-- Q3. Top 10 products by revenue
SELECT product, category,
       ROUND(SUM(revenue),2)        AS revenue,
       SUM(quantity)                AS units_sold,
       ROUND(AVG(rating),2)         AS rating
FROM orders GROUP BY product ORDER BY revenue DESC LIMIT 10;

-- Q4. Regional performance
SELECT region,
       ROUND(SUM(revenue),2)                 AS revenue,
       COUNT(DISTINCT customer_id)           AS unique_customers,
       ROUND(AVG(revenue),2)                 AS avg_order
FROM orders GROUP BY region ORDER BY revenue DESC;

-- Q5. Channel revenue analysis
SELECT channel,
       ROUND(SUM(revenue),2)   AS revenue,
       COUNT(*)                AS orders,
       ROUND(AVG(revenue),2)   AS avg_order
FROM orders GROUP BY channel ORDER BY revenue DESC;

-- Q6. Customer lifetime value (CLV)
SELECT c.customer_id,
       COUNT(o.order_id)        AS total_orders,
       ROUND(SUM(o.revenue),2)  AS lifetime_value,
       ROUND(AVG(o.revenue),2)  AS avg_order_value,
       MAX(o.date)              AS last_purchase_date
FROM customers c
JOIN orders o ON c.customer_id = o.customer_id
GROUP BY c.customer_id
ORDER BY lifetime_value DESC LIMIT 20;

-- Q7. Year-over-year growth
SELECT year,
       ROUND(SUM(revenue),2)   AS total_revenue,
       COUNT(order_id)         AS total_orders,
       ROUND(AVG(revenue),2)   AS avg_order_value
FROM orders GROUP BY year ORDER BY year;

-- Q8. Revenue by category + region (pivot-style)
SELECT category, region,
       ROUND(SUM(revenue),2)   AS revenue
FROM orders
GROUP BY category, region
ORDER BY category, revenue DESC;

-- Q9. Discount impact on revenue
SELECT
    CASE WHEN discount = 0    THEN 'No Discount'
         WHEN discount <= 0.1 THEN '1-10%'
         WHEN discount <= 0.2 THEN '11-20%'
         ELSE '20%+' END       AS discount_band,
    COUNT(*)                   AS orders,
    ROUND(AVG(revenue),2)      AS avg_revenue,
    ROUND(SUM(revenue),2)      AS total_revenue
FROM orders
GROUP BY discount_band
ORDER BY avg_revenue DESC;

-- Q10. Rating distribution by category
SELECT category,
       SUM(CASE WHEN rating = 5 THEN 1 ELSE 0 END) AS five_star,
       SUM(CASE WHEN rating = 4 THEN 1 ELSE 0 END) AS four_star,
       SUM(CASE WHEN rating = 3 THEN 1 ELSE 0 END) AS three_star,
       SUM(CASE WHEN rating <= 2 THEN 1 ELSE 0 END) AS low_rating
FROM orders GROUP BY category ORDER BY five_star DESC;
