from pathlib import Path

import duckdb
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT_DIR = Path(__file__).resolve().parents[2]

DB_PATH = ROOT_DIR / "data/warehouse/growthiq.duckdb"
REPORT_DIR = ROOT_DIR / "reports/eda"
FIGURE_DIR = ROOT_DIR / "reports/figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


# 1. Monthly sales visualization

def plot_monthly_sales():

    df = pd.read_csv(
        REPORT_DIR / "monthly_sales.csv",
        parse_dates=["month"]
    )

    # Exclude the incomplete final month
    df = df[df["month"] < df["month"].max()]

    plt.figure(figsize=(14, 6))

    sns.lineplot(
        data=df,
        x="month",
        y="gross_sales",
        marker="o"
    )

    plt.title("Monthly Gross Sales")
    plt.xlabel("Month")
    plt.ylabel("Gross Sales (£)")
    plt.xticks(rotation=45)
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "monthly_sales.png", dpi=300
    )

    plt.close()


# 2. Sentiment visualization

def plot_sentiment():

    df = pd.read_csv(
        REPORT_DIR / "sentiment_analysis.csv"
    )

    plt.figure(figsize=(8, 5))

    sns.barplot(
        data=df,
        x="sentiment",
        y="percentage"
    )

    plt.title("Customer Review Sentiment")
    plt.ylabel("Percentage of Reviews")
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "sentiment_analysis.png", dpi=300
    )

    plt.close()


# 3. Duplicate transaction sensitivity analysis

def duplicate_sensitivity(conn):

    query = """
        SELECT
            COUNT(*) AS original_sales_records,

            COUNT(*) FILTER (
                WHERE NOT is_duplicate
            ) AS deduplicated_sales_records,

            SUM(line_amount) AS original_gross_sales,

            SUM(line_amount) FILTER (
                WHERE NOT is_duplicate
            ) AS deduplicated_gross_sales

        FROM retail.transactions
        WHERE transaction_type = 'sale'
    """

    df = conn.execute(query).df()

    df["sales_difference"] = (
        df["original_gross_sales"] -
        df["deduplicated_gross_sales"]
    )

    df.to_csv(
        REPORT_DIR / "duplicate_sensitivity.csv",
        index=False
    )

    print("\nDUPLICATE SENSITIVITY")
    print(df.to_string(index=False))


# 4. Customer cohort retention analysis

def cohort_analysis(conn):

    query = """
        WITH customer_activity AS (

            SELECT DISTINCT
                customer_id,
                DATE_TRUNC(
                    'month', invoice_date
                ) AS activity_month

            FROM retail.transactions

            WHERE transaction_type = 'sale'
              AND customer_id IS NOT NULL

              -- Exclude incomplete December 2011
              AND invoice_date < DATE '2011-12-01'
        ),

        customer_cohorts AS (

            SELECT
                customer_id,
                MIN(activity_month) AS cohort_month

            FROM customer_activity
            GROUP BY customer_id
        ),

        cohort_activity AS (

            SELECT
                c.cohort_month,

                DATE_DIFF(
                    'month',
                    c.cohort_month,
                    a.activity_month
                ) AS month_number,

                COUNT(DISTINCT a.customer_id)
                    AS active_customers

            FROM customer_activity a

            JOIN customer_cohorts c
                ON a.customer_id = c.customer_id

            GROUP BY 1, 2
        )

        SELECT *
        FROM cohort_activity
        ORDER BY cohort_month, month_number
    """

    df = conn.execute(query).df()

    cohort = df.pivot(
        index="cohort_month",
        columns="month_number",
        values="active_customers"
    )

    cohort = cohort.reindex(columns=range(24))

    # Fill observed inactive months with zero,
    # while preserving unobservable future months.

    for date in cohort.index:

        max_month = (
            (2011 - date.year) * 12
            + 11 - date.month
        )

        for month in cohort.columns:

            if month <= max_month:
                if pd.isna(cohort.loc[date, month]):
                    cohort.loc[date, month] = 0

            else:
                cohort.loc[date, month] = float("nan")

    cohort_size = cohort[0]

    retention = cohort.div(
        cohort_size, axis=0
    ) * 100

    retention.index = pd.to_datetime(
        retention.index
    ).strftime("%Y-%m")

    retention.to_csv(
        REPORT_DIR / "cohort_retention.csv"
    )

    cohort.to_csv(
        REPORT_DIR / "cohort_customer_counts.csv"
    )

    cohort_size.to_csv(
        REPORT_DIR / "cohort_sizes.csv"
    )

    plt.figure(figsize=(20, 12))

    sns.heatmap(
        retention,
        annot=True,
        fmt=".0f",
        cmap="YlGnBu",
        vmin=0,
        vmax=100,
        cbar_kws={"label": "Retention (%)"}
    )

    plt.title("Monthly Customer Cohort Retention")
    plt.xlabel("Months Since First Observed Purchase")
    plt.ylabel("Customer Cohort")
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "cohort_retention.png",
        dpi=300
    )

    plt.close()

    print("\nCOHORT RETENTION (%)")
    print(retention.round(2).to_string())


# 5. Campaign visualization

def plot_campaigns():

    df = pd.read_csv(
        REPORT_DIR / "campaign_performance.csv"
    )

    plt.figure(figsize=(9, 5))

    sns.barplot(
        data=df,
        x="segment",
        y="conversion_rate"
    )

    plt.title("Marketing Campaign Conversion Rates")
    plt.xlabel("Experimental Group")
    plt.ylabel("Conversion Rate (%)")
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "campaign_conversion.png",
        dpi=300
    )

    plt.close()


# 6. Master advanced EDA pipeline

def run_advanced_eda():

    plot_monthly_sales()
    plot_sentiment()
    plot_campaigns()

    with duckdb.connect(
        str(DB_PATH), read_only=True
    ) as conn:

        duplicate_sensitivity(conn)
        cohort_analysis(conn)

    print("\nAdvanced EDA completed successfully.")


if __name__ == "__main__":
    run_advanced_eda()