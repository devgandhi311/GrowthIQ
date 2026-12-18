from pathlib import Path

import duckdb
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[2]

DB_PATH = ROOT_DIR / "data/warehouse/growthiq.duckdb"

FEATURE_DIR = ROOT_DIR / "data/features"

FEATURE_DIR.mkdir(parents=True, exist_ok=True)


SNAPSHOTS = {
    "2010-06-01": "train",
    "2010-09-01": "train",
    "2010-12-01": "train",
    "2011-03-01": "train",
    "2011-06-01": "validation",
    "2011-09-01": "test"
}


FEATURE_QUERY = """

WITH params AS (

    SELECT CAST(? AS DATE) AS cutoff

),

-- 1. Aggregate transaction lines into daily invoice-level orders

orders AS (

    SELECT
        customer_id,
        invoice_id,
        CAST(invoice_date AS DATE) AS order_date,
        SUM(line_amount) AS order_value,
        SUM(quantity) AS order_units,
        COUNT(DISTINCT product_id) AS unique_products

    FROM retail.transactions

    WHERE transaction_type = 'sale'
      AND customer_id IS NOT NULL
      AND is_duplicate = FALSE

    GROUP BY 1, 2, 3

),

-- 2. Historical purchases only

history AS (

    SELECT
        o.*,

        DATE_DIFF(
            'day',

            LAG(order_date) OVER (
                PARTITION BY customer_id
                ORDER BY order_date, invoice_id
            ),

            order_date

        ) AS purchase_gap_days

    FROM orders o

    CROSS JOIN params p

    WHERE o.order_date < p.cutoff

),

-- 3. Customer-level features

customer_features AS (

    SELECT

        h.customer_id,

        p.cutoff AS snapshot_date,

        -- RFM features

        DATE_DIFF(
            'day', MAX(order_date), p.cutoff
        ) AS recency,

        COUNT(*) AS frequency,

        SUM(order_value) AS monetary,

        -- Customer tenure

        DATE_DIFF(
            'day', MIN(order_date), p.cutoff
        ) AS tenure_days,

        -- Purchase behaviour

        AVG(order_value) AS avg_order_value,

        MEDIAN(order_value) AS median_order_value,

        STDDEV_SAMP(order_value)
            AS order_value_std,

        MAX(order_value) AS max_order_value,

        AVG(order_units) AS avg_basket_units,

        AVG(unique_products) AS avg_basket_products,

        AVG(purchase_gap_days)
            AS avg_purchase_gap,

        STDDEV_SAMP(purchase_gap_days)
            AS purchase_gap_std,

        -- Rolling purchase frequency

        COUNT(*) FILTER (
            WHERE order_date >=
                p.cutoff - INTERVAL '30 days'
        ) AS orders_30d,

        COUNT(*) FILTER (
            WHERE order_date >=
                p.cutoff - INTERVAL '60 days'
        ) AS orders_60d,

        COUNT(*) FILTER (
            WHERE order_date >=
                p.cutoff - INTERVAL '90 days'
        ) AS orders_90d,

        -- Rolling spending

        COALESCE(SUM(order_value) FILTER (
            WHERE order_date >=
                p.cutoff - INTERVAL '30 days'
        ), 0) AS spending_30d,

        COALESCE(SUM(order_value) FILTER (
            WHERE order_date >=
                p.cutoff - INTERVAL '60 days'
        ), 0) AS spending_60d,

        COALESCE(SUM(order_value) FILTER (
            WHERE order_date >=
                p.cutoff - INTERVAL '90 days'
        ), 0) AS spending_90d,

        -- Previous 90-day behaviour

        COUNT(*) FILTER (
            WHERE order_date >=
                p.cutoff - INTERVAL '180 days'

              AND order_date <
                p.cutoff - INTERVAL '90 days'
        ) AS previous_orders_90d,

        COALESCE(SUM(order_value) FILTER (
            WHERE order_date >=
                p.cutoff - INTERVAL '180 days'

              AND order_date <
                p.cutoff - INTERVAL '90 days'
        ), 0) AS previous_spending_90d

    FROM history h

    CROSS JOIN params p

    GROUP BY h.customer_id, p.cutoff

    -- Eligible customers: purchased in past 180 days

    HAVING MAX(order_date) >=
        p.cutoff - INTERVAL '180 days'

),

-- 4. Future outcomes for supervised learning

future_targets AS (

    SELECT

        o.customer_id,

        COUNT(*) AS future_orders_90d,

        SUM(order_value) AS future_spending_90d

    FROM orders o

    CROSS JOIN params p

    WHERE o.order_date >= p.cutoff

      AND o.order_date <
          p.cutoff + INTERVAL '90 days'

    GROUP BY o.customer_id

)

-- 5. Assemble features and targets

SELECT

    f.*,

    COALESCE(t.future_orders_90d, 0)
        AS future_orders_90d,

    COALESCE(t.future_spending_90d, 0)
        AS future_spending_90d,

    CASE

        WHEN COALESCE(t.future_orders_90d, 0) = 0
        THEN 1

        ELSE 0

    END AS inactive_90d

FROM customer_features f

LEFT JOIN future_targets t

    ON f.customer_id = t.customer_id

"""


# 6. Additional behavioural features

def engineer_features(df):

    df = df.copy()

    df["spending_change_90d"] = (
        df["spending_90d"]
        - df["previous_spending_90d"]
    )

    df["frequency_change_90d"] = (
        df["orders_90d"]
        - df["previous_orders_90d"]
    )

    df["spending_volatility"] = (
        df["order_value_std"]
        / df["avg_order_value"].replace(0, float("nan"))
    )

    df["purchase_gap_ratio"] = (
        df["recency"]
        / df["avg_purchase_gap"].replace(0, float("nan"))
    )

    df["single_order_customer"] = (
        df["frequency"] == 1
    ).astype(int)

    return df


# 7. Feature store pipeline

def build_customer_features():

    snapshots = []

    with duckdb.connect(
        str(DB_PATH),
        read_only=True
    ) as conn:

        for cutoff, split in SNAPSHOTS.items():

            df = conn.execute(
                FEATURE_QUERY, [cutoff]
            ).df()

            df = engineer_features(df)

            df["split"] = split

            df["label_end"] = (
                pd.Timestamp(cutoff)
                + pd.Timedelta(days=90)
            )

            snapshots.append(df)

            print(f"\nSnapshot: {cutoff}")
            print(f"Split: {split}")
            print(f"Customers: {len(df):,}")

            print(
                f"Inactivity rate: "
                f"{df['inactive_90d'].mean():.2%}"
            )

    features = pd.concat(
        snapshots,
        ignore_index=True
    )

    # Validate customer snapshot uniqueness

    assert not features.duplicated(
        subset=["customer_id", "snapshot_date"]
    ).any()

    assert features["recency"].ge(1).all()

    assert features["future_orders_90d"].ge(0).all()

    assert features["future_spending_90d"].ge(0).all()

    output_path = FEATURE_DIR / "customer_features.parquet"

    features.to_parquet(
        output_path,
        index=False
    )

    print("\nFEATURE STORE SUMMARY")
    print(features.groupby("split").size())

    print(f"\nFinal shape: {features.shape}")

    print("\nMissing values:")
    print(features.isna().sum())

    print(f"\nSaved: {output_path}")

    return features


if __name__ == "__main__":

    build_customer_features()