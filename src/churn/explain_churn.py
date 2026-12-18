from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.inspection import permutation_importance
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss


ROOT_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT_DIR / "models/churn/churn_model.joblib"

FEATURE_PATH = (
    ROOT_DIR / "data/features/customer_features.parquet"
)

REPORT_DIR = ROOT_DIR / "reports/churn"
FIGURE_DIR = ROOT_DIR / "reports/figures"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42


# 1. LOAD MODEL AND DATA

def load_data():

    artifact = joblib.load(MODEL_PATH)

    model = artifact["model"]
    features = artifact["features"]
    target = artifact["target"]

    df = pd.read_parquet(FEATURE_PATH)

    validation = df[df["split"] == "validation"].copy()

    test = df[df["split"] == "test"].copy()

    return model, features, target, validation, test


# 2. PERMUTATION FEATURE IMPORTANCE

def analyze_feature_importance(
    model, features, target, validation
):

    result = permutation_importance(

        model,

        validation[features],

        validation[target],

        scoring="average_precision",

        n_repeats=10,

        random_state=RANDOM_STATE,

        n_jobs=1
    )

    importance = pd.DataFrame({

        "feature": features,

        "importance_mean": result.importances_mean,

        "importance_std": result.importances_std

    }).sort_values(
        "importance_mean",
        ascending=False
    )

    importance.to_csv(
        REPORT_DIR / "feature_importance.csv",
        index=False
    )

    print("\nPERMUTATION FEATURE IMPORTANCE")
    print(importance.head(15).to_string(index=False))

    plt.figure(figsize=(10, 7))

    sns.barplot(
        data=importance.head(15),
        x="importance_mean",
        y="feature"
    )

    plt.title("Churn Model Feature Importance")

    plt.xlabel("Decrease in Average Precision")

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "churn_feature_importance.png",
        dpi=300
    )

    plt.close()


# 3. SHAP EXPLAINABILITY

def generate_shap(model, features, validation):

    try:
        import shap

    except ImportError:

        print("\nSHAP unavailable. Skipping SHAP analysis.")
        return

    sample = validation[features].sample(
        n=min(500, len(validation)),
        random_state=RANDOM_STATE
    )

    preprocessing = model[:-1]

    X_transformed = preprocessing.transform(sample)

    feature_names = (
        preprocessing.get_feature_names_out(features)
    )

    X_transformed = pd.DataFrame(
        X_transformed,
        columns=feature_names
    )

    classifier = model.named_steps["model"]

    explainer = shap.TreeExplainer(classifier)

    shap_values = explainer.shap_values(
        X_transformed
    )

    # Handle different SHAP output formats

    if isinstance(shap_values, list):

        shap_values = shap_values[1]

    else:

        shap_values = np.asarray(shap_values)

        if shap_values.ndim == 3:
            shap_values = shap_values[:, :, 1]

    importance = pd.DataFrame({

        "feature": feature_names,

        "mean_absolute_shap": np.abs(
            shap_values
        ).mean(axis=0)

    }).sort_values(
        "mean_absolute_shap",
        ascending=False
    )

    importance.to_csv(
        REPORT_DIR / "shap_importance.csv",
        index=False
    )

    print("\nSHAP FEATURE IMPORTANCE")
    print(importance.head(15).to_string(index=False))

    shap.summary_plot(
        shap_values,
        X_transformed,
        max_display=15,
        show=False
    )

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "churn_shap_summary.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# 4. CUSTOMER RISK RANKING

def analyze_customer_risk(
    model, features, target, test
):

    df = test.copy()

    df["churn_probability"] = model.predict_proba(
        df[features]
    )[:, 1]

    df = df.sort_values(
        "churn_probability",
        ascending=False
    ).reset_index(drop=True)

    df["risk_rank"] = np.arange(1, len(df) + 1)

    df["risk_percentile"] = (
        100 * (1 - (df["risk_rank"] - 1) / len(df))
    )

    df["risk_category"] = pd.cut(

        df["risk_percentile"],

        bins=[0, 30, 60, 90, 100],

        labels=[
            "Low",
            "Medium",
            "High",
            "Very High"
        ],

        include_lowest=True

    )

    risk_summary = (
        df.groupby("risk_category", observed=True)
        .agg(
            customers=("customer_id", "count"),
            avg_probability=("churn_probability", "mean"),
            actual_inactivity_rate=(target, "mean")
        )
        .reset_index()
    )

    print("\nCUSTOMER RISK SEGMENTS")
    print(risk_summary.to_string(index=False))

    risk_summary.to_csv(
        REPORT_DIR / "customer_risk_summary.csv",
        index=False
    )

    columns = [
        "customer_id",
        "snapshot_date",
        "churn_probability",
        "risk_rank",
        "risk_percentile",
        "risk_category"
    ]

    df[columns].to_parquet(
        REPORT_DIR / "customer_risk_ranking.parquet",
        index=False
    )

    return df


# 5. LIFT AND GAINS ANALYSIS

def analyze_lift(df, target):

    baseline = df[target].mean()

    total_inactive = df[target].sum()

    results = []

    for fraction in [0.10, 0.20, 0.30, 0.40, 0.50]:

        n = int(np.ceil(len(df) * fraction))

        selected = df.head(n)

        inactivity_rate = selected[target].mean()

        results.append({

            "targeted_pct": fraction * 100,

            "customers": n,

            "inactive_customers": selected[target].sum(),

            "precision": inactivity_rate,

            "recall": (
                selected[target].sum()
                / total_inactive
            ),

            "lift": inactivity_rate / baseline

        })

    results = pd.DataFrame(results)

    results.to_csv(
        REPORT_DIR / "churn_lift_analysis.csv",
        index=False
    )

    print("\nCUSTOMER LIFT ANALYSIS")
    print(results.round(4).to_string(index=False))

    plt.figure(figsize=(9, 5))

    sns.lineplot(
        data=results,
        x="targeted_pct",
        y="lift",
        marker="o"
    )

    plt.axhline(
        1,
        linestyle="--",
        color="red",
        label="Random targeting"
    )

    plt.title("Customer Churn Lift Curve")
    plt.xlabel("Customers Targeted (%)")
    plt.ylabel("Lift")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "churn_lift_curve.png",
        dpi=300
    )

    plt.close()


# 6. PROBABILITY CALIBRATION

def probability_logit(probabilities):

    p = np.clip(probabilities, 1e-6, 1 - 1e-6)

    return np.log(p / (1 - p)).reshape(-1, 1)


def analyze_calibration(
    model, features, target, validation, test
):

    val_probs = model.predict_proba(
        validation[features]
    )[:, 1]

    test_probs = model.predict_proba(
        test[features]
    )[:, 1]

    # Fit sigmoid calibration using validation only

    calibrator = LogisticRegression()

    calibrator.fit(
        probability_logit(val_probs),
        validation[target]
    )

    calibrated_probs = calibrator.predict_proba(
        probability_logit(test_probs)
    )[:, 1]

    results = pd.DataFrame([

        {
            "model": "Original",
            "brier_score": brier_score_loss(
                test[target], test_probs
            ),
            "log_loss": log_loss(
                test[target], test_probs
            )
        },

        {
            "model": "Sigmoid calibrated",
            "brier_score": brier_score_loss(
                test[target], calibrated_probs
            ),
            "log_loss": log_loss(
                test[target], calibrated_probs
            )
        }

    ])

    print("\nCALIBRATION ANALYSIS")
    print(results.to_string(index=False))

    results.to_csv(
        REPORT_DIR / "calibration_comparison.csv",
        index=False
    )

    plt.figure(figsize=(8, 6))

    for name, probabilities in [

        ("Original", test_probs),

        ("Calibrated", calibrated_probs)

    ]:

        actual, predicted = calibration_curve(
            test[target],
            probabilities,
            n_bins=10,
            strategy="quantile"
        )

        plt.plot(
            predicted,
            actual,
            marker="o",
            label=name
        )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
        label="Perfect calibration"
    )

    plt.xlabel("Predicted probability")
    plt.ylabel("Observed inactivity rate")
    plt.title("Churn Probability Calibration")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "churn_calibration.png",
        dpi=300
    )

    plt.close()

    # Save separately without replacing original model

    joblib.dump(
        calibrator,
        ROOT_DIR / "models/churn/sigmoid_calibrator.joblib"
    )


# 7. MASTER PIPELINE

def run_explainability():

    model, features, target, validation, test = load_data()

    analyze_feature_importance(
        model, features, target, validation
    )

    ranked_customers = analyze_customer_risk(
        model, features, target, test
    )

    analyze_lift(
        ranked_customers, target
    )

    analyze_calibration(
        model, features, target, validation, test
    )

    generate_shap(
        model, features, validation
    )

    print("\nChurn explainability completed successfully.")


if __name__ == "__main__":
    run_explainability()