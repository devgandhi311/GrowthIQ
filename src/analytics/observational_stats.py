from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from scipy import stats
from statsmodels.stats.proportion import proportion_confint


ROOT_DIR = Path(__file__).resolve().parents[2]

DB_PATH = ROOT_DIR / "data/warehouse/growthiq.duckdb"
REPORT_DIR = ROOT_DIR / "reports/statistical_analysis"
EDA_DIR = ROOT_DIR / "reports/eda"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42


def save_report(name, df):

    df.to_csv(REPORT_DIR / f"{name}.csv", index=False)

    print(f"\n{'=' * 60}")
    print(name.upper())
    print(f"{'=' * 60}")
    print(df.head(10).to_string(index=False))


# 1. DISCOUNT VS PRODUCT RATING

def discount_rating_analysis(conn):

    df = conn.execute("""
        SELECT
            pid,
            discount_percentage,
            product_rating
        FROM flipkart.products
        WHERE valid_price = TRUE
          AND product_rating IS NOT NULL
    """).df()

    df = df.drop_duplicates(subset=["pid"])

    correlation, p_value = stats.spearmanr(
        df["discount_percentage"],
        df["product_rating"]
    )

    result = pd.DataFrame([{
        "sample_size": len(df),
        "spearman_correlation": correlation,
        "p_value": p_value
    }])

    save_report("discount_rating_correlation", result)


# 2. PRODUCT CATEGORY PRICING

def category_price_analysis(conn):

    df = conn.execute("""
        SELECT
            pid,
            product_category_tree,
            discounted_price
        FROM flipkart.products
        WHERE valid_price = TRUE
    """).df()

    df = df.drop_duplicates(subset=["pid"])

    df["category"] = (
        df["product_category_tree"]
        .str.split(">>").str[0]
        .str.strip(" []\"'")
    )

    top_categories = (
        df["category"].value_counts().head(5).index
    )

    groups = [
        df.loc[
            df["category"] == category,
            "discounted_price"
        ].to_numpy()
        for category in top_categories
    ]

    statistic, p_value = stats.kruskal(*groups)

    result = pd.DataFrame([{
        "test": "Kruskal-Wallis",
        "categories": ", ".join(top_categories),
        "sample_size": sum(map(len, groups)),
        "statistic": statistic,
        "p_value": p_value
    }])

    save_report("category_price_test", result)

    summary = (
        df[df["category"].isin(top_categories)]
        .groupby("category")["discounted_price"]
        .agg(["count", "mean", "median", "std"])
        .reset_index()
    )

    save_report("category_price_summary", summary)


# 3. RATING VS SENTIMENT

def rating_sentiment_analysis(conn):

    df = conn.execute("""
        SELECT rating, sentiment
        FROM flipkart.reviews
        WHERE is_duplicate = FALSE
          AND rating IS NOT NULL
          AND sentiment IN (
              'positive', 'negative', 'neutral'
          )
    """).df()

    contingency = pd.crosstab(
        df["rating"],
        df["sentiment"]
    )

    chi2, p_value, dof, expected = (
        stats.chi2_contingency(contingency)
    )

    n = contingency.to_numpy().sum()

    cramers_v = np.sqrt(
        chi2 / (
            n * min(
                contingency.shape[0] - 1,
                contingency.shape[1] - 1
            )
        )
    )

    result = pd.DataFrame([{
        "sample_size": n,
        "chi_square": chi2,
        "degrees_of_freedom": dof,
        "p_value_naive": p_value,
        "cramers_v": cramers_v,
        "minimum_expected_count": expected.min()
    }])

    save_report("rating_sentiment_test", result)

    save_report(
        "rating_sentiment_contingency",
        contingency.reset_index()
    )


# 4. BOOTSTRAP CUSTOMER SPENDING

def customer_spending_bootstrap(conn):

    df = conn.execute("""
        SELECT
            customer_id,
            SUM(line_amount) AS total_spending
        FROM retail.transactions
        WHERE transaction_type = 'sale'
          AND customer_id IS NOT NULL
          AND is_duplicate = FALSE
        GROUP BY customer_id
    """).df()

    values = df["total_spending"].to_numpy()

    rng = np.random.default_rng(RANDOM_STATE)

    bootstrap_means = []
    bootstrap_medians = []

    n_iterations = 2000

    for _ in range(n_iterations):

        sample = rng.choice(
            values,
            size=len(values),
            replace=True
        )

        bootstrap_means.append(np.mean(sample))
        bootstrap_medians.append(np.median(sample))

    result = pd.DataFrame([
        {
            "metric": "mean_customer_spending",
            "estimate": np.mean(values),
            "ci_lower": np.percentile(
                bootstrap_means, 2.5
            ),
            "ci_upper": np.percentile(
                bootstrap_means, 97.5
            )
        },
        {
            "metric": "median_customer_spending",
            "estimate": np.median(values),
            "ci_lower": np.percentile(
                bootstrap_medians, 2.5
            ),
            "ci_upper": np.percentile(
                bootstrap_medians, 97.5
            )
        }
    ])

    result["sample_size"] = len(values)
    result["bootstrap_iterations"] = n_iterations

    save_report("customer_spending_bootstrap", result)


# 5. CUSTOMER RETENTION CONFIDENCE INTERVALS

def retention_confidence_intervals():

    df = pd.read_csv(
        EDA_DIR / "cohort_customer_counts.csv"
    )

    df = df.dropna(subset=["0", "1"]).copy()

    cohort_size = df["0"].astype(int)
    retained = df["1"].astype(int)

    lower, upper = proportion_confint(
        count=retained.to_numpy(),
        nobs=cohort_size.to_numpy(),
        alpha=0.05,
        method="wilson"
    )

    result = pd.DataFrame({
        "cohort_month": df["cohort_month"],
        "cohort_size": cohort_size,
        "retained_customers": retained,
        "retention_rate_pct": retained / cohort_size * 100,
        "ci_lower_pct": lower * 100,
        "ci_upper_pct": upper * 100
    })

    save_report("retention_confidence_intervals", result)


# 6. MASTER PIPELINE

def run_observational_stats():

    with duckdb.connect(
        str(DB_PATH), read_only=True
    ) as conn:

        discount_rating_analysis(conn)
        category_price_analysis(conn)
        rating_sentiment_analysis(conn)
        customer_spending_bootstrap(conn)

    retention_confidence_intervals()

    print("\nObservational statistical analysis completed.")


if __name__ == "__main__":
    run_observational_stats()