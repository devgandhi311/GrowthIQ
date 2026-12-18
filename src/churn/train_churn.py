from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    confusion_matrix,
    RocCurveDisplay,
    PrecisionRecallDisplay
)

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier


ROOT_DIR = Path(__file__).resolve().parents[2]

FEATURE_PATH = (
    ROOT_DIR / "data/features/customer_features.parquet"
)

MODEL_DIR = ROOT_DIR / "models/churn"
REPORT_DIR = ROOT_DIR / "reports/churn"
FIGURE_DIR = ROOT_DIR / "reports/figures"

for directory in [MODEL_DIR, REPORT_DIR, FIGURE_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

TARGET = "inactive_90d"

EXCLUDED_COLUMNS = [
    "customer_id",
    "snapshot_date",
    "split",
    "label_end",
    "future_orders_90d",
    "future_spending_90d",
    "inactive_90d"
]


# 1. LOAD AND PREPARE DATA

def prepare_data():

    df = pd.read_parquet(FEATURE_PATH)

    df["snapshot_date"] = pd.to_datetime(
        df["snapshot_date"]
    )

    df["label_end"] = pd.to_datetime(
        df["label_end"]
    )

    features = [
        col for col in df.columns
        if col not in EXCLUDED_COLUMNS
    ]

    assert len(features) == 25

    train = df[df["split"] == "train"].copy()
    validation = df[df["split"] == "validation"].copy()
    test = df[df["split"] == "test"].copy()

    train = train.reset_index(drop=True)

    # Verify that target windows do not cross splits

    assert (
        train["label_end"].max()
        <= validation["snapshot_date"].min()
    )

    assert (
        validation["label_end"].max()
        <= test["snapshot_date"].min()
    )

    print(f"Predictive features: {len(features)}")
    print(f"Training samples: {len(train):,}")
    print(f"Validation samples: {len(validation):,}")
    print(f"Test samples: {len(test):,}")

    return train, validation, test, features


# 2. CREATE EXPANDING-WINDOW CROSS-VALIDATION

def create_temporal_cv(train):

    dates = sorted(
        train["snapshot_date"].unique()
    )

    folds = []

    for i in range(1, len(dates)):

        cutoff = dates[i]

        train_indices = np.flatnonzero(
            (train["snapshot_date"] < cutoff)
            &
            (train["label_end"] <= cutoff)
        )

        validation_indices = np.flatnonzero(
            train["snapshot_date"] == cutoff
        )

        if len(train_indices) and len(validation_indices):

            folds.append(
                (train_indices, validation_indices)
            )

    if not folds:
        raise ValueError("No valid temporal CV folds")

    print(f"Temporal CV folds: {len(folds)}")

    return folds


# 3. MODEL CONFIGURATIONS

def get_models():

    return {

        "LogisticRegression": (

            Pipeline([

                ("imputer", SimpleImputer(
                    strategy="median",
                    add_indicator=True
                )),

                ("scaler", StandardScaler()),

                ("model", LogisticRegression(
                    max_iter=3000,
                    random_state=RANDOM_STATE
                ))

            ]),

            {
                "model__alpha": [100, 10, 1, 0.1]
            }

        ),

        "RandomForest": (

            Pipeline([

                ("imputer", SimpleImputer(
                    strategy="median",
                    add_indicator=True
                )),

                ("model", RandomForestClassifier(
                    n_estimators=200,
                    random_state=RANDOM_STATE,
                    n_jobs=-1
                ))

            ]),

            {
                "model__max_depth": [5, 10, None],
                "model__min_samples_leaf": [5, 15]
            }

        ),

        "XGBoost": (

            Pipeline([

                ("imputer", SimpleImputer(
                    strategy="median",
                    add_indicator=True
                )),

                ("model", XGBClassifier(
                    n_estimators=200,
                    learning_rate=0.05,
                    eval_metric="logloss",
                    tree_method="hist",
                    random_state=RANDOM_STATE,
                    n_jobs=2
                ))

            ]),

            {
                "model__max_depth": [3, 5],
                "model__reg_lambda": [1, 5]
            }

        ),

        "LightGBM": (

            Pipeline([

                ("imputer", SimpleImputer(
                    strategy="median",
                    add_indicator=True
                )),

                ("model", LGBMClassifier(
                    n_estimators=200,
                    learning_rate=0.05,
                    random_state=RANDOM_STATE,
                    verbosity=-1,
                    n_jobs=2
                ))

            ]),

            {
                "model__num_leaves": [15, 31],
                "model__min_child_samples": [20, 50]
            }

        )

    }


# 4. MODEL EVALUATION

def evaluate(y_true, probabilities, threshold=0.5):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    return {

        "threshold": threshold,

        "accuracy": accuracy_score(
            y_true, predictions
        ),

        "precision": precision_score(
            y_true, predictions,
            zero_division=0
        ),

        "recall": recall_score(
            y_true, predictions,
            zero_division=0
        ),

        "f1_score": f1_score(
            y_true, predictions,
            zero_division=0
        ),

        "roc_auc": roc_auc_score(
            y_true, probabilities
        ),

        "average_precision": average_precision_score(
            y_true, probabilities
        ),

        "brier_score": brier_score_loss(
            y_true, probabilities
        )

    }


# 5. TRAIN AND COMPARE MODELS

def train_models(train, validation, features):

    X_train = train[features]
    y_train = train[TARGET]

    X_validation = validation[features]
    y_validation = validation[TARGET]

    cv = create_temporal_cv(train)

    results = []
    trained_models = {}

    for name, (pipeline, params) in get_models().items():

        print(f"\nTraining {name}...")

        search = GridSearchCV(

            estimator=pipeline,

            param_grid=params,

            scoring="average_precision",

            cv=cv,

            n_jobs=1,

            refit=True,

            error_score="raise"

        )

        search.fit(X_train, y_train)

        model = search.best_estimator_

        probabilities = model.predict_proba(
            X_validation
        )[:, 1]

        metrics = evaluate(
            y_validation,
            probabilities
        )

        metrics["model"] = name

        metrics["cv_average_precision"] = (
            search.best_score_
        )

        metrics["best_parameters"] = str(
            search.best_params_
        )

        results.append(metrics)

        trained_models[name] = model

        print(
            f"Validation ROC-AUC: "
            f"{metrics['roc_auc']:.4f}"
        )

        print(
            f"Validation AP: "
            f"{metrics['average_precision']:.4f}"
        )

        print(f"Best parameters: {search.best_params_}")

    results = pd.DataFrame(results)

    results = results.sort_values(
        "average_precision",
        ascending=False
    )

    results.to_csv(
        REPORT_DIR / "model_comparison.csv",
        index=False
    )

    print("\nMODEL COMPARISON")

    print(
        results.drop(columns=["best_parameters"])
        .round(4)
        .to_string(index=False)
    )

    best_name = results.iloc[0]["model"]

    print(f"\nBest model: {best_name}")

    return best_name, trained_models[best_name]


# 6. OPTIMIZE CLASSIFICATION THRESHOLD

def optimize_threshold(model, validation, features):

    probabilities = model.predict_proba(
        validation[features]
    )[:, 1]

    precision, recall, thresholds = (
        precision_recall_curve(
            validation[TARGET],
            probabilities
        )
    )

    f1_values = (
        2 * precision[:-1] * recall[:-1]
        /
        np.maximum(
            precision[:-1] + recall[:-1],
            1e-10
        )
    )

    best_index = np.argmax(f1_values)

    threshold = float(thresholds[best_index])

    print(f"\nOptimal threshold: {threshold:.4f}")

    print(
        f"Validation F1: "
        f"{f1_values[best_index]:.4f}"
    )

    return threshold


# 7. FINAL TEST EVALUATION

def test_model(model, test, features, threshold):

    probabilities = model.predict_proba(
        test[features]
    )[:, 1]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    metrics = evaluate(
        test[TARGET],
        probabilities,
        threshold
    )

    metrics["random_baseline_ap"] = (
        test[TARGET].mean()
    )

    print("\nFINAL TEST METRICS")

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    pd.DataFrame([metrics]).to_csv(
        REPORT_DIR / "test_metrics.csv",
        index=False
    )

    output = test[[
        "customer_id",
        "snapshot_date",
        TARGET
    ]].copy()

    output["churn_probability"] = probabilities
    output["predicted_churn"] = predictions

    output.to_parquet(
        REPORT_DIR / "churn_predictions.parquet",
        index=False
    )

    return probabilities, predictions


# 8. GENERATE EVALUATION CHARTS

def plot_results(test, probabilities, predictions):

    y_true = test[TARGET]

    # Confusion matrix

    cm = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    )

    plt.figure(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Active", "Inactive"],
        yticklabels=["Active", "Inactive"]
    )

    plt.title("Customer Churn Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "churn_confusion_matrix.png",
        dpi=300
    )

    plt.close()

    # ROC curve

    RocCurveDisplay.from_predictions(
        y_true,
        probabilities
    )

    plt.title("Customer Churn ROC Curve")
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "churn_roc_curve.png",
        dpi=300
    )

    plt.close()

    # Precision-recall curve

    PrecisionRecallDisplay.from_predictions(
        y_true,
        probabilities
    )

    plt.title("Customer Churn Precision-Recall Curve")
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "churn_pr_curve.png",
        dpi=300
    )

    plt.close()


# 9. MASTER TRAINING PIPELINE

def run_churn_pipeline():

    train, validation, test, features = prepare_data()

    best_name, model = train_models(
        train,
        validation,
        features
    )

    threshold = optimize_threshold(
        model,
        validation,
        features
    )

    probabilities, predictions = test_model(
        model,
        test,
        features,
        threshold
    )

    joblib.dump(
        {
            "model": model,
            "model_name": best_name,
            "features": features,
            "threshold": threshold,
            "target": TARGET,
            "prediction_horizon_days": 90
        },
        MODEL_DIR / "churn_model.joblib"
    )

    plot_results(
        test,
        probabilities,
        predictions
    )

    print("\nChurn prediction pipeline completed successfully.")


if __name__ == "__main__":
    run_churn_pipeline()