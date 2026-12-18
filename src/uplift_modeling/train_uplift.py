from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = ROOT / "models/uplift"
REPORT_DIR = ROOT / "reports/uplift"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

NUMERICAL = [
    "recency",
    "history",
    "mens",
    "womens",
    "newbie"
]

CATEGORICAL = [
    "zip_code",
    "channel"
]

FEATURES = NUMERICAL + CATEGORICAL

CAMPAIGNS = [
    "No E-Mail",
    "Mens E-Mail",
    "Womens E-Mail"
]


def build_model():

    preprocessing = ColumnTransformer([

        ("numeric", StandardScaler(), NUMERICAL),

        ("categorical", OneHotEncoder(
            handle_unknown="ignore"
        ), CATEGORICAL)

    ])

    return Pipeline([

        ("preprocessing", preprocessing),

        ("classifier", LogisticRegression(
            max_iter=1000,
            random_state=42
        ))

    ])


def evaluate_policy(test, recommended, propensity):

    actual = test["segment"].to_numpy()

    outcomes = test["conversion"].to_numpy()

    weights = (

        (actual == recommended).astype(float)

        / test["segment"].map(propensity).to_numpy()

    )

    if weights.sum() == 0:
        raise ValueError("No matching campaign assignments")

    return {

        "estimated_conversion_rate":

            np.sum(weights * outcomes) / weights.sum(),

        "matching_customers":

            int((actual == recommended).sum())

    }


def run_uplift():

    df = pd.read_parquet(
        ROOT / "data/processed/experiments.parquet"
    )

    train, test = train_test_split(

        df,

        test_size=0.30,

        random_state=42,

        stratify=df["segment"]

    )

    models = {}

    probabilities = {}

    # Train one model per experimental group

    for campaign in CAMPAIGNS:

        group = train[
            train["segment"] == campaign
        ]

        model = build_model()

        model.fit(
            group[FEATURES],
            group["conversion"]
        )

        models[campaign] = model

        probabilities[campaign] = model.predict_proba(
            test[FEATURES]
        )[:, 1]

    predictions = pd.DataFrame(
        probabilities,
        index=test.index
    )

    predictions["mens_uplift"] = (

        predictions["Mens E-Mail"]

        - predictions["No E-Mail"]

    )

    predictions["womens_uplift"] = (

        predictions["Womens E-Mail"]

        - predictions["No E-Mail"]

    )

    predictions["recommended_campaign"] = (

        predictions[CAMPAIGNS].idxmax(axis=1)

    )

    print("\nRECOMMENDED CAMPAIGN DISTRIBUTION")

    print(
        predictions["recommended_campaign"].value_counts()
    )

    # Evaluate policies using randomized assignments

    propensity = train["segment"].value_counts(
        normalize=True
    )

    best_fixed = (

        train.groupby("segment")["conversion"]

        .mean().idxmax()

    )

    policies = {

        "No Email":

            np.repeat("No E-Mail", len(test)),

        "Best Fixed Campaign":

            np.repeat(best_fixed, len(test)),

        "Personalized Campaign":

            predictions["recommended_campaign"].to_numpy()

    }

    results = []

    for name, recommendations in policies.items():

        metrics = evaluate_policy(

            test,

            recommendations,

            propensity

        )

        metrics["policy"] = name

        results.append(metrics)

    results = pd.DataFrame(results)

    baseline = results.loc[

        results["policy"] == "No Email",

        "estimated_conversion_rate"

    ].iloc[0]

    results["incremental_conversion_pp"] = (

        results["estimated_conversion_rate"]

        - baseline

    ) * 100

    print("\nMARKETING POLICY EVALUATION")
    print(results.round(6).to_string(index=False))

    results.to_csv(

        REPORT_DIR / "uplift_policy_comparison.csv",

        index=False

    )

    predictions["actual_campaign"] = test["segment"]

    predictions["actual_conversion"] = test["conversion"]

    predictions.to_parquet(

        REPORT_DIR / "campaign_recommendations.parquet",

        index=False

    )

    joblib.dump(

        {
            "models": models,
            "features": FEATURES,
            "campaigns": CAMPAIGNS
        },

        MODEL_DIR / "uplift_model.joblib"

    )

    print("\nUplift modeling completed successfully.")


if __name__ == "__main__":
    run_uplift()