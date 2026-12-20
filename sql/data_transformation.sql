WITH item_summary AS (
    SELECT
        oi.order_id,
        COUNT(*) AS item_count,
        COUNT(DISTINCT oi.product_id) AS unique_products,
        COUNT(DISTINCT oi.seller_id) AS seller_count,
        SUM(oi.price) AS total_order_value,
        SUM(oi.freight_value) AS total_freight_cost,
        AVG(p.product_weight_g) AS avg_product_weight,
        AVG(p.product_length_cm) AS avg_product_length,
        AVG(p.product_height_cm) AS avg_product_height,
        AVG(p.product_width_cm) AS avg_product_width
    FROM order_items oi
    LEFT JOIN products p
        ON oi.product_id = p.product_id
    GROUP BY oi.order_id
),

category_summary AS (
    SELECT
        oi.order_id,
        COALESCE(
            ct.product_category_name_english,
            p.product_category_name,
            'Unknown'
        ) AS product_category,
        COUNT(*) AS category_count
    FROM order_items oi
    LEFT JOIN products p
        ON oi.product_id = p.product_id
    LEFT JOIN category_translation ct
        ON p.product_category_name = ct.product_category_name
    GROUP BY 1, 2
),

ranked_categories AS (
    SELECT *,
        ROW_NUMBER() OVER (
            PARTITION BY order_id
            ORDER BY category_count DESC, product_category
        ) AS category_rank
    FROM category_summary
)

SELECT
    o.order_id,
    o.customer_id,
    o.order_status,
    o.order_purchase_timestamp,
    o.order_approved_at,
    o.order_delivered_carrier_date,
    o.order_delivered_customer_date,
    o.order_estimated_delivery_date,
    c.customer_city,
    c.customer_state,
    i.item_count,
    i.unique_products,
    i.seller_count,
    i.total_order_value,
    i.total_freight_cost,
    i.avg_product_weight,
    i.avg_product_length,
    i.avg_product_height,
    i.avg_product_width,
    rc.product_category

FROM orders o

LEFT JOIN customers c
    ON o.customer_id = c.customer_id

LEFT JOIN item_summary i
    ON o.order_id = i.order_id

LEFT JOIN ranked_categories rc
    ON o.order_id = rc.order_id
    AND rc.category_rank = 1;
