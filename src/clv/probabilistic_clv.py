from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from scipy.stats import spearmanr

from lifetimes import BetaGeoFitter, GammaGammaFitter

from src.clv.train_clv import evaluate


ROOT_DIR = Path(__file__).resolve().parents[2]

DB_PATH = ROOT_DIR / "data/warehouse/growthiq.duckdb"

FEATURE_PATH = (
    ROOT_DIR / "data/features/customer_features.parquet"
)

REPORT_DIR = ROOT_DIR / "reports/clv"
MODEL_DIR = ROOT_DIR / "models/clv"
FIGURE_DIR = ROOT_DIR / "reports/figures"

for directory in [REPORT_DIR, MODEL_DIR, FIGURE_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

HORIZON = 90

SNAPSHOTS = {
    "validation": "2011-06-01",
    "test": "2011-09-01"
}


# 1. LOAD CUSTOMER PURCHASE HISTORY

def load_purchase_history():

    query = """

        SELECT

            customer_id,

            CAST(invoice_date AS DATE)
                AS purchase_date,

            SUM(line_amount) AS daily_spending

        FROM retail.transactions

        WHERE transaction_type = 'sale'
          AND customer_id IS NOT NULL
          AND is_duplicate = FALSE

        GROUP BY 1, 2

        ORDER BY 1, 2

    """

    with duckdb.connect(

        str(DB_PATH),

        read_only=True

    ) as conn:

        df = conn.execute(query).df()

    df["purchase_date"] = pd.to_datetime(
        df["purchase_date"]
    )

    df["customer_id"] = df["customer_id"].astype(
        "string"
    )

    return df


# 2. BUILD PROBABILISTIC RFM DATA

def build_rfm(df, cutoff):

    cutoff = pd.Timestamp(cutoff)

    history = df[
        df["purchase_date"] < cutoff
    ].copy()

    history = history.sort_values([

        "customer_id",

        "purchase_date"

    ])

    history["purchase_number"] = (

        history.groupby("customer_id")

        .cumcount()

    )

    summary = (

        history.groupby("customer_id")

        .agg(

            purchase_days=("purchase_date", "count"),

            first_purchase=("purchase_date", "min"),

            last_purchase=("purchase_date", "max")

        )

    )

    # Number of repeat purchase days

    summary["frequency"] = (
        summary["purchase_days"] - 1
    )

    # Time between first and last purchase

    summary["recency"] = (

        summary["last_purchase"]

        - summary["first_purchase"]

    ).dt.days

    # Total observed customer age

    summary["T"] = (

        cutoff - summary["first_purchase"]

    ).dt.days

    # Average spending on repeat purchase days

    repeat_purchases = history[

        history["purchase_number"] > 0

    ]

    monetary = (

        repeat_purchases.groupby("customer_id")

        ["daily_spending"].mean()

    )

    summary["monetary_value"] = (
        monetary.reindex(summary.index).fillna(0)
    )

    assert summary["frequency"].ge(0).all()

    assert (
        summary["T"] >= summary["recency"]
    ).all()

    return summary


# 3. FIT BG/NBD MODEL

def train_bgnbd(summary):

    model = BetaGeoFitter(
        penalizer_coef=0.001
    )

    model.fit(

        summary["frequency"],

        summary["recency"],

        summary["T"]

    )

    print("\nBG/NBD PARAMETERS")
    print(model.params_)

    return model


# 4. FIT GAMMA-GAMMA MODEL

def train_gamma_gamma(summary):

    returning = summary[

        (summary["frequency"] > 0)

        &

        (summary["monetary_value"] > 0)

    ].copy()

    correlation, p_value = spearmanr(

        returning["frequency"],

        returning["monetary_value"]

    )

    print("\nGAMMA-GAMMA ASSUMPTION CHECK")

    print(f"Returning customers: {len(returning):,}")
    print(f"Frequency-value correlation: {correlation:.4f}")
    print(f"P-value: {p_value:.6g}")

    model = GammaGammaFitter(
        penalizer_coef=0.001
    )

    model.fit(

        returning["frequency"],

        returning["monetary_value"],

        q_constraint=True

    )

    if model.params_["q"] <= 1:

        raise ValueError(
            "Gamma-Gamma population mean is not finite"
        )

    print("\nGAMMA-GAMMA PARAMETERS")
    print(model.params_)

    return model


# 5. PREDICT CUSTOMER VALUE

def predict_value(summary, bgnbd, gamma_gamma):

    df = summary.copy()

    df["probability_alive"] = (

        bgnbd.conditional_probability_alive(

            df["frequency"],

            df["recency"],

            df["T"]

        )

    )

    df["expected_spending_per_purchase_day"] = (

        gamma_gamma.conditional_expected_average_profit(

            df["frequency"],

            df["monetary_value"]

        )

    )

    for horizon in [30, 90, 180, 365]:

        df[f"expected_purchase_days_{horizon}d"] = (

            bgnbd
            .conditional_expected_number_of_purchases_up_to_time(

                horizon,

                df["frequency"],

                df["recency"],

                df["T"]

            )

        )

        df[f"expected_spending_{horizon}d"] = (

            df[f"expected_purchase_days_{horizon}d"]

            *

            df["expected_spending_per_purchase_day"]

        )

        assert np.isfinite(
            df[f"expected_spending_{horizon}d"]
        ).all()

        assert df[
            f"expected_spending_{horizon}d"
        ].ge(0).all()

    return df.reset_index()


# 6. EVALUATE A HISTORICAL SNAPSHOT

def evaluate_snapshot(history, features, split, cutoff):

    print(f"\n{'=' * 60}")

    print(f"SNAPSHOT: {cutoff} | {split.upper()}")

    # Fit using only transactions before the cutoff

    summary = build_rfm(history, cutoff)

    bgnbd = train_bgnbd(summary)

    gamma_gamma = train_gamma_gamma(summary)

    predictions = predict_value(

        summary,

        bgnbd,

        gamma_gamma

    )

    eligible = features[

        features["split"] == split

    ][[

        "customer_id",

        "snapshot_date",

        "future_spending_90d"

    ]].copy()

    eligible["customer_id"] = eligible[
        "customer_id"
    ].astype("string")

    evaluation = eligible.merge(

        predictions,

        on="customer_id",

        how="left",

        validate="one_to_one"

    )

    if evaluation["expected_spending_90d"].isna().any():

        raise ValueError(
            "Missing predictions for eligible customers"
        )

    metrics = evaluate(

        evaluation["future_spending_90d"],

        evaluation["expected_spending_90d"]

    )

    metrics["split"] = split

    metrics["model"] = "BG/NBD + Gamma-Gamma"

    print("\nPROBABILISTIC CLV METRICS")

    for key, value in metrics.items():

        print(f"{key}: {value}")

    evaluation.to_parquet(

        REPORT_DIR / f"probabilistic_clv_{split}.parquet",

        index=False

    )

    print("\nTOP 10 CUSTOMERS BY EXPECTED 90-DAY VALUE")

    print(

        evaluation.sort_values(

            "expected_spending_90d",

            ascending=False

        )[[

            "customer_id",

            "expected_purchase_days_90d",

            "expected_spending_per_purchase_day",

            "expected_spending_90d",

            "expected_spending_365d"

        ]].head(10).round(2).to_string(index=False)

    )

    return metrics, evaluation, bgnbd, gamma_gamma


# 7. COMPARE WITH MACHINE LEARNING

def compare_models(results):

    probabilistic = pd.DataFrame(results)

    ml_validation = pd.read_csv(

        REPORT_DIR / "clv_model_comparison.csv"

    )

    ml_test = pd.read_csv(

        REPORT_DIR / "clv_test_metrics.csv"

    )

    selected_model = ml_test.iloc[0]["model"]

    validation_row = ml_validation[

        ml_validation["model"] == selected_model

    ].copy()

    validation_row["split"] = "validation"

    ml_test["split"] = "test"

    comparison = pd.concat([

        probabilistic,

        validation_row,

        ml_test

    ], ignore_index=True)

    columns = [

        "split",

        "model",

        "mae",

        "rmse",

        "r2_score",

        "wape_pct",

        "revenue_bias_pct"

    ]

    comparison = comparison[columns]

    print("\nMACHINE LEARNING VS PROBABILISTIC CLV")
    print(comparison.round(4).to_string(index=False))

    comparison.to_csv(

        REPORT_DIR / "clv_final_comparison.csv",

        index=False

    )


# 8. VISUALIZE CUSTOMER VALUE

def plot_customer_value(df):

    values = df["expected_spending_90d"]

    plt.figure(figsize=(10, 6))

    plt.hist(

        np.log1p(values),

        bins=50,

        color="steelblue",

        edgecolor="white"

    )

    plt.title("Probabilistic Customer Value Distribution")

    plt.xlabel("Log Expected 90-Day Spending")

    plt.ylabel("Customers")

    plt.tight_layout()

    plt.savefig(

        FIGURE_DIR / "probabilistic_clv_distribution.png",

        dpi=300

    )

    plt.close()


# 9. MASTER PIPELINE

def run_probabilistic_clv():

    history = load_purchase_history()

    features = pd.read_parquet(FEATURE_PATH)

    features["snapshot_date"] = pd.to_datetime(
        features["snapshot_date"]
    )

    results = []

    for split, cutoff in SNAPSHOTS.items():

        assert (
            features.loc[
                features["split"] == split,
                "snapshot_date"
            ] == pd.Timestamp(cutoff)
        ).all()

        metrics, evaluation, bgnbd, gamma_gamma = (

            evaluate_snapshot(
                history,
                features,
                split,
                cutoff
            )

        )

        results.append(metrics)

        joblib.dump(

            {
                "bgnbd": bgnbd,

                "gamma_gamma": gamma_gamma,

                "cutoff": cutoff,

                "purchase_unit": "day"
            },

            MODEL_DIR / f"probabilistic_clv_{split}.joblib"

        )

        if split == "test":

            plot_customer_value(evaluation)

    compare_models(results)

    print("\nProbabilistic CLV completed successfully.")


if __name__ == "__main__":
    run_probabilistic_clv()