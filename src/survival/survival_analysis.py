from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.utils import concordance_index

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    brier_score_loss,
    roc_auc_score,
    average_precision_score
)


ROOT_DIR = Path(__file__).resolve().parents[2]

DB_PATH = ROOT_DIR / "data/warehouse/growthiq.duckdb"

FEATURE_PATH = (
    ROOT_DIR / "data/features/customer_features.parquet"
)

REPORT_DIR = ROOT_DIR / "reports/survival"
MODEL_DIR = ROOT_DIR / "models/survival"
FIGURE_DIR = ROOT_DIR / "reports/figures"

for directory in [REPORT_DIR, MODEL_DIR, FIGURE_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

HORIZON = 90

FEATURES = [
    "recency",
    "frequency",
    "monetary",
    "tenure_days",
    "avg_order_value",
    "avg_basket_products",
    "orders_90d",
    "spending_90d"
]


# 1. BUILD SURVIVAL DATASET

def build_survival_data():

    df = pd.read_parquet(FEATURE_PATH)

    df["snapshot_date"] = pd.to_datetime(
        df["snapshot_date"]
    )

    df["label_end"] = pd.to_datetime(
        df["label_end"]
    )

    snapshots = df[[
        "customer_id",
        "snapshot_date",
        "label_end"
    ]].copy()

    query = """

        WITH purchase_days AS (

            SELECT DISTINCT

                customer_id,

                CAST(invoice_date AS DATE)
                    AS purchase_date

            FROM retail.transactions

            WHERE transaction_type = 'sale'
              AND customer_id IS NOT NULL
              AND is_duplicate = FALSE

        )

        SELECT

            s.customer_id,

            s.snapshot_date,

            MIN(p.purchase_date)
                AS next_purchase_date

        FROM snapshots s

        LEFT JOIN purchase_days p

            ON s.customer_id = p.customer_id

            AND p.purchase_date >= s.snapshot_date

            AND p.purchase_date < s.label_end

        GROUP BY 1, 2

    """

    with duckdb.connect(
        str(DB_PATH), read_only=True
    ) as conn:

        conn.register("snapshots", snapshots)

        outcomes = conn.execute(query).df()

    outcomes["snapshot_date"] = pd.to_datetime(
        outcomes["snapshot_date"]
    )

    outcomes["next_purchase_date"] = pd.to_datetime(
        outcomes["next_purchase_date"]
    )

    df = df.merge(

        outcomes,

        on=["customer_id", "snapshot_date"],

        how="left",

        validate="one_to_one"

    )

    # Event: customer makes another purchase

    df["event_observed"] = (
        df["next_purchase_date"].notna()
    ).astype(int)

    # Day of the next purchase, or censoring at day 90

    df["duration"] = (

        (
            df["next_purchase_date"] -
            df["snapshot_date"]
        ).dt.days + 1

    ).fillna(HORIZON).astype(int)

    assert df["duration"].between(1, HORIZON).all()

    assert (
        df["event_observed"]
        == 1 - df["inactive_90d"]
    ).all()

    df.to_parquet(

        ROOT_DIR / "data/features/customer_survival.parquet",

        index=False

    )

    print("\nSURVIVAL DATASET")

    print(f"Total observations: {len(df):,}")

    print(f"Observed events: {df['event_observed'].sum():,}")

    print(
        f"Censored observations: "
        f"{(1 - df['event_observed']).sum():,}"
    )

    return df


# 2. PREPARE TEMPORAL DATASETS

def prepare_datasets(df):

    train = df[df["split"] == "train"].copy()

    # Use one historical snapshot per customer
    # to avoid repeated observations in Cox fitting.

    train = train[
        train["snapshot_date"] ==
        train["snapshot_date"].max()
    ].copy()

    validation = df[
        df["split"] == "validation"
    ].copy()

    test = df[
        df["split"] == "test"
    ].copy()

    return train, validation, test


# 3. KAPLAN-MEIER ANALYSIS

def kaplan_meier_analysis(train):

    train = train.copy()

    train["recency_group"] = pd.cut(

        train["recency"],

        bins=[0, 30, 90, np.inf],

        labels=[
            "Recent: 1-30 days",
            "Moderate: 31-90 days",
            "Inactive: 91+ days"
        ]

    )

    results = []

    fig, ax = plt.subplots(figsize=(11, 6))

    for group, data in train.groupby(
        "recency_group",
        observed=True
    ):

        kmf = KaplanMeierFitter()

        kmf.fit(

            durations=data["duration"],

            event_observed=data["event_observed"],

            label=str(group)

        )

        kmf.plot_survival_function(
            ax=ax,
            ci_show=True
        )

        results.append({

            "customer_group": str(group),

            "customers": len(data),

            "no_purchase_probability_30d":
                float(kmf.predict(30)),

            "no_purchase_probability_60d":
                float(kmf.predict(60)),

            "no_purchase_probability_90d":
                float(kmf.predict(90)),

            "median_time_to_purchase":
                kmf.median_survival_time_

        })

    ax.set_title("Time Until Next Purchase")

    ax.set_xlabel("Days Since Snapshot")

    ax.set_ylabel("Probability of No Purchase Yet")

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "kaplan_meier_curves.png",
        dpi=300
    )

    plt.close()

    results = pd.DataFrame(results)

    results.to_csv(
        REPORT_DIR / "kaplan_meier_summary.csv",
        index=False
    )

    print("\nKAPLAN-MEIER RESULTS")
    print(results.round(4).to_string(index=False))


# 4. COX FEATURE PREPROCESSING

def transform_features(df, scaler, fit=False):

    X = np.log1p(df[FEATURES])

    if fit:

        transformed = scaler.fit_transform(X)

    else:

        transformed = scaler.transform(X)

    return pd.DataFrame(

        transformed,

        columns=FEATURES,

        index=df.index

    )


# 5. TRAIN COX PROPORTIONAL HAZARDS MODEL

def train_cox_model(train):

    scaler = StandardScaler()

    X = transform_features(
        train, scaler, fit=True
    )

    X["duration"] = train["duration"]

    X["event_observed"] = train["event_observed"]

    model = CoxPHFitter(
        penalizer=0.1
    )

    model.fit(

        X,

        duration_col="duration",

        event_col="event_observed"

    )

    summary = model.summary.reset_index()

    summary.to_csv(
        REPORT_DIR / "cox_model_summary.csv",
        index=False
    )

    print("\nCOX MODEL SUMMARY")

    print(

        summary[[
            "covariate",
            "coef",
            "exp(coef)",
            "p"
        ]].round(4).to_string(index=False)

    )

    joblib.dump(

        {
            "model": model,
            "scaler": scaler,
            "features": FEATURES,
            "horizon": HORIZON
        },

        MODEL_DIR / "cox_survival_model.joblib"

    )

    return model, scaler


# 6. MODEL EVALUATION

def evaluate_model(model, scaler, df, split):

    X = transform_features(df, scaler)

    hazards = model.predict_partial_hazard(X)

    # Higher purchase hazard means shorter waiting time

    c_index = concordance_index(

        df["duration"],

        -hazards.to_numpy().ravel(),

        df["event_observed"]

    )

    survival = model.predict_survival_function(

        X,

        times=[30, 60, 90]

    )

    probability_90d = (
        survival.loc[90].to_numpy()
    )

    results = {

        "split": split,

        "customers": len(df),

        "concordance_index": c_index,

        "roc_auc_90d": roc_auc_score(

            df["inactive_90d"],

            probability_90d

        ),

        "average_precision_90d":

            average_precision_score(

                df["inactive_90d"],

                probability_90d

            ),

        "brier_score_90d": brier_score_loss(

            df["inactive_90d"],

            probability_90d

        )

    }

    print(f"\n{split.upper()} SURVIVAL METRICS")

    for key, value in results.items():

        print(f"{key}: {value}")

    predictions = df[[
        "customer_id",
        "snapshot_date"
    ]].copy()

    for day in [30, 60, 90]:

        predictions[f"no_purchase_probability_{day}d"] = (
            survival.loc[day].to_numpy()
        )

    predictions.to_parquet(

        REPORT_DIR / f"{split}_survival_predictions.parquet",

        index=False

    )

    return results


# 7. PLOT COX HAZARD RATIOS

def plot_hazard_ratios(model):

    plt.figure(figsize=(9, 6))

    model.plot(
        hazard_ratios=True
    )

    plt.title("Cox Model - Purchase Hazard Ratios")

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "cox_hazard_ratios.png",
        dpi=300
    )

    plt.close()


# 8. MASTER SURVIVAL PIPELINE

def run_survival_analysis():

    df = build_survival_data()

    train, validation, test = prepare_datasets(df)

    print(f"\nTraining customers: {len(train):,}")
    print(f"Validation customers: {len(validation):,}")
    print(f"Testing customers: {len(test):,}")

    kaplan_meier_analysis(train)

    model, scaler = train_cox_model(train)

    validation_metrics = evaluate_model(
        model, scaler, validation, "validation"
    )

    test_metrics = evaluate_model(
        model, scaler, test, "test"
    )

    pd.DataFrame([

        validation_metrics,

        test_metrics

    ]).to_csv(

        REPORT_DIR / "survival_model_metrics.csv",

        index=False

    )

    plot_hazard_ratios(model)

    print("\nSurvival analysis completed successfully.")


if __name__ == "__main__":
    run_survival_analysis()