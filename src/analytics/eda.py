from pathlib import Path
import duckdb

ROOT_DIR = Path(__file__).resolve().parents[2]

DB_PATH = ROOT_DIR / "data/warehouse/growthiq.duckdb"
REPORT_DIR = ROOT_DIR / "reports/eda"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


QUERIES = {

    # 1. Product Intelligence

    "product_overview": """
        SELECT
            COUNT(*) AS total_products,
            COUNT(DISTINCT brand) AS brand_labels,
            AVG(retail_price) AS avg_retail_price,
            MEDIAN(retail_price) AS median_retail_price,
            AVG(discounted_price) AS avg_selling_price,
            AVG(discount_percentage) AS avg_discount,
            AVG(product_rating) AS avg_rating
        FROM flipkart.products
        WHERE valid_price = TRUE
    """,

    "brand_analysis": """
        SELECT
            brand,
            COUNT(*) AS product_count,
            AVG(discounted_price) AS avg_price,
            AVG(discount_percentage) AS avg_discount,
            AVG(product_rating) AS avg_rating
        FROM flipkart.products
        WHERE brand != 'Unknown'
          AND valid_price = TRUE
        GROUP BY brand
        ORDER BY product_count DESC
        LIMIT 20
    """,

    # 2. Customer Review Intelligence

    "sentiment_analysis": """
        SELECT
            sentiment,
            COUNT(*) AS review_count,
            ROUND(
                COUNT(*) * 100.0 /
                SUM(COUNT(*)) OVER(), 2
            ) AS percentage,
            AVG(rating) AS avg_rating
        FROM flipkart.reviews
        GROUP BY sentiment
        ORDER BY review_count DESC
    """,

    "product_satisfaction": """
        SELECT
            product_name,
            COUNT(*) AS review_count,
            AVG(rating) AS avg_rating,
            AVG(
                CASE WHEN sentiment = 'negative'
                THEN 1.0 ELSE 0.0 END
            ) AS negative_review_rate
        FROM flipkart.reviews
        WHERE is_duplicate = FALSE
        GROUP BY product_name
        HAVING COUNT(*) >= 30
        ORDER BY negative_review_rate DESC
    """,

    # 3. Transaction Intelligence

    "sales_overview": """
        SELECT
            COUNT(*) AS sales_records,
            COUNT(DISTINCT invoice_id) AS total_orders,
            COUNT(DISTINCT customer_id) AS known_customers,
            COUNT(DISTINCT product_id) AS products_sold,
            SUM(quantity) AS units_sold,
            SUM(line_amount) AS gross_sales,
            SUM(line_amount) /
                NULLIF(COUNT(DISTINCT invoice_id), 0)
                AS avg_order_value
        FROM retail.transactions
        WHERE transaction_type = 'sale'
    """,

    "monthly_sales": """
        SELECT
            DATE_TRUNC('month', invoice_date) AS month,
            COUNT(DISTINCT invoice_id) AS orders,
            COUNT(DISTINCT customer_id) AS known_customers,
            SUM(quantity) AS units_sold,
            SUM(line_amount) AS gross_sales
        FROM retail.transactions
        WHERE transaction_type = 'sale'
        GROUP BY month
        ORDER BY month
    """,

    "country_analysis": """
        SELECT
            country,
            COUNT(DISTINCT customer_id) AS known_customers,
            COUNT(DISTINCT invoice_id) AS orders,
            SUM(line_amount) AS gross_sales
        FROM retail.transactions
        WHERE transaction_type = 'sale'
        GROUP BY country
        ORDER BY gross_sales DESC
    """,

    "customer_purchase_analysis": """
        SELECT
            customer_id,
            COUNT(DISTINCT invoice_id) AS order_count,
            SUM(quantity) AS units_purchased,
            SUM(line_amount) AS total_spending,
            MIN(invoice_date) AS first_purchase,
            MAX(invoice_date) AS last_purchase
        FROM retail.transactions
        WHERE transaction_type = 'sale'
          AND customer_id IS NOT NULL
        GROUP BY customer_id
        ORDER BY total_spending DESC
    """,

    "transaction_quality": """
        SELECT
            transaction_type,
            COUNT(*) AS records,
            SUM(CASE WHEN is_duplicate
                THEN 1 ELSE 0 END) AS duplicate_records,
            SUM(line_amount) AS total_line_amount
        FROM retail.transactions
        GROUP BY transaction_type
    """,

    # 4. Marketing Experiment Intelligence

    "campaign_performance": """
        SELECT
            segment,
            COUNT(*) AS customers,
            SUM(visit) AS total_visits,
            SUM(conversion) AS total_conversions,
            AVG(visit) * 100 AS visit_rate,
            AVG(conversion) * 100 AS conversion_rate,
            SUM(spend) AS total_spending,
            AVG(spend) AS avg_spend_per_customer
        FROM marketing.experiments
        GROUP BY segment
        ORDER BY conversion_rate DESC
    """
}


def run_eda():

    with duckdb.connect(str(DB_PATH), read_only=True) as conn:

        for name, query in QUERIES.items():

            df = conn.execute(query).df()

            output_path = REPORT_DIR / f"{name}.csv"

            df.to_csv(output_path, index=False)

            print(f"\n{'=' * 60}")
            print(name.upper())
            print(f"{'=' * 60}")

            print(df.head(10).to_string(index=False))
            print(f"\nSaved: {output_path.name}")

    print("\nEDA reports generated successfully.")


if __name__ == "__main__":
    run_eda()