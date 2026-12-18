from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_squared_log_error,
    r2_score
)

from xgboost import XGBRegressor
from lightgbm import LGBMRegressor


ROOT_DIR = Path(__file__).resolve().parents[2]

FEATURE_PATH = (
    ROOT_DIR / "data/features/customer_features.parquet"
)

MODEL_DIR = ROOT_DIR / "models/clv"
REPORT_DIR = ROOT_DIR / "reports/clv"
FIGURE_DIR = ROOT_DIR / "reports/figures"

for directory in [MODEL_DIR, REPORT_DIR, FIGURE_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

TARGET = "future_spending_90d"

EXCLUDED_COLUMNS = [
    "customer_id",
    "snapshot_date",
    "split",
    "label_end",
    "future_orders_90d",
    "future_spending_90d",
    "inactive_90d"
]


# 1. PREPARE DATA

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

    assert df[TARGET].ge(0).all()

    train = df[
        df["split"] == "train"
    ].copy().reset_index(drop=True)

    validation = df[
        df["split"] == "validation"
    ].copy()

    test = df[
        df["split"] == "test"
    ].copy()

    assert (
        train["label_end"].max()
        <= validation["snapshot_date"].min()
    )

    assert (
        validation["label_end"].max()
        <= test["snapshot_date"].min()
    )

    print(f"Training samples: {len(train):,}")
    print(f"Validation samples: {len(validation):,}")
    print(f"Testing samples: {len(test):,}")
    print(f"Features: {len(features)}")

    return train, validation, test, features


# 2. TEMPORAL CROSS-VALIDATION

def create_temporal_cv(train):

    dates = sorted(
        train["snapshot_date"].unique()
    )

    folds = []

    for date in dates[1:]:

        training_indices = np.flatnonzero(

            (train["snapshot_date"] < date)

            &

            (train["label_end"] <= date)

        )

        validation_indices = np.flatnonzero(
            train["snapshot_date"] == date
        )

        if len(training_indices) and len(validation_indices):

            folds.append(
                (training_indices, validation_indices)
            )

    if not folds:
        raise ValueError("No valid temporal folds")

    return folds


# 3. MODEL CONFIGURATIONS

def get_models():

    return {

        "RandomForest": (

            RandomForestRegressor(

                n_estimators=200,

                random_state=RANDOM_STATE,

                n_jobs=-1

            ),

            {
                "model__max_depth": [5, 10, None],
                "model__min_samples_leaf": [5, 15]
            }

        ),

        "XGBoost": (

            XGBRegressor(

                objective="reg:tweedie",

                n_estimators=200,

                learning_rate=0.05,

                tree_method="hist",

                random_state=RANDOM_STATE,

                n_jobs=2

            ),

            {
                "model__max_depth": [3, 5],
                "model__tweedie_variance_power": [1.3, 1.7]
            }

        ),

        "LightGBM": (

            LGBMRegressor(

                objective="tweedie",

                n_estimators=200,

                learning_rate=0.05,

                random_state=RANDOM_STATE,

                verbosity=-1,

                n_jobs=2

            ),

            {
                "model__num_leaves": [15, 31],

                "model__tweedie_variance_power": [
                    1.3, 1.7
                ]
            }

        )

    }


# 4. EVALUATE REGRESSION PERFORMANCE

def evaluate(y_true, predictions):

    y_true = np.asarray(y_true)

    predictions = np.maximum(
        np.asarray(predictions), 0
    )

    actual_total = y_true.sum()

    predicted_total = predictions.sum()

    return {

        "mae": mean_absolute_error(
            y_true, predictions
        ),

        "rmse": np.sqrt(
            mean_squared_error(y_true, predictions)
        ),

        "rmsle": np.sqrt(
            mean_squared_log_error(
                y_true, predictions
            )
        ),

        "r2_score": r2_score(
            y_true, predictions
        ),

        "wape_pct": (

            np.abs(y_true - predictions).sum()

            / actual_total * 100

        ) if actual_total > 0 else np.nan,

        "actual_revenue": actual_total,

        "predicted_revenue": predicted_total,

        "revenue_bias_pct": (

            (predicted_total - actual_total)

            / actual_total * 100

        ) if actual_total > 0 else np.nan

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

    # Baseline 1: Historical training mean

    dummy = DummyRegressor(strategy="mean")

    dummy.fit(X_train, y_train)

    metrics = evaluate(

        y_validation,

        dummy.predict(X_validation)

    )

    metrics["model"] = "MeanBaseline"

    results.append(metrics)

    trained_models["MeanBaseline"] = dummy

    # Baseline 2: Last 90 days of spending

    metrics = evaluate(

        y_validation,

        validation["spending_90d"]

    )

    metrics["model"] = "RecentSpendingBaseline"

    results.append(metrics)

    trained_models["RecentSpendingBaseline"] = None

    # Machine learning models

    for name, (regressor, params) in get_models().items():

        print(f"\nTraining {name}...")

        pipeline = Pipeline([

            ("imputer", SimpleImputer(

                strategy="median",

                add_indicator=True

            )),

            ("model", regressor)

        ])

        search = GridSearchCV(

            estimator=pipeline,

            param_grid=params,

            scoring="neg_root_mean_squared_error",

            cv=cv,

            n_jobs=1,

            refit=True,

            error_score="raise"

        )

        search.fit(X_train, y_train)

        model = search.best_estimator_

        predictions = model.predict(X_validation)

        metrics = evaluate(
            y_validation, predictions
        )

        metrics["model"] = name

        metrics["cv_rmse"] = -search.best_score_

        metrics["best_parameters"] = str(
            search.best_params_
        )

        results.append(metrics)

        trained_models[name] = model

        print(f"Validation MAE: {metrics['mae']:.2f}")
        print(f"Validation RMSE: {metrics['rmse']:.2f}")
        print(f"Validation R2: {metrics['r2_score']:.4f}")

    results = pd.DataFrame(results)

    results = results.sort_values(
        "rmse",
        ascending=True
    )

    results.to_csv(

        REPORT_DIR / "clv_model_comparison.csv",

        index=False

    )

    print("\nMODEL COMPARISON")

    print(

        results[[
            "model",
            "mae",
            "rmse",
            "rmsle",
            "r2_score",
            "wape_pct",
            "revenue_bias_pct"
        ]].round(4).to_string(index=False)

    )

    best_name = results.iloc[0]["model"]

    print(f"\nBest model: {best_name}")

    return best_name, trained_models[best_name]


# 6. FINAL TEST EVALUATION

def test_model(name, model, test, features):

    if name == "RecentSpendingBaseline":

        predictions = test["spending_90d"].to_numpy()

    else:

        predictions = model.predict(
            test[features]
        )

    predictions = np.maximum(
        predictions, 0
    )

    metrics = evaluate(
        test[TARGET], predictions
    )

    metrics["model"] = name

    print("\nFINAL TEST METRICS")

    for key, value in metrics.items():

        print(f"{key}: {value}")

    pd.DataFrame([metrics]).to_csv(

        REPORT_DIR / "clv_test_metrics.csv",

        index=False

    )

    output = test[[

        "customer_id",

        "snapshot_date",

        TARGET

    ]].copy()

    output["predicted_spending_90d"] = predictions

    output = output.sort_values(

        "predicted_spending_90d",

        ascending=False

    ).reset_index(drop=True)

    output["value_rank"] = (
        np.arange(1, len(output) + 1)
    )

    output.to_parquet(

        REPORT_DIR / "customer_clv_predictions.parquet",

        index=False

    )

    return output


# 7. CUSTOMER VALUE CONCENTRATION

def analyze_value_segments(df):

    results = []

    total_actual = df[TARGET].sum()

    for fraction in [0.1, 0.2, 0.3, 0.5]:

        n = int(np.ceil(
            len(df) * fraction
        ))

        selected = df.head(n)

        actual_revenue = selected[TARGET].sum()

        results.append({

            "top_customers_pct": fraction * 100,

            "customers": n,

            "actual_revenue": actual_revenue,

            "predicted_revenue":

                selected["predicted_spending_90d"].sum(),

            "actual_revenue_share_pct": (

                actual_revenue / total_actual * 100

            ) if total_actual > 0 else np.nan

        })

    results = pd.DataFrame(results)

    results.to_csv(

        REPORT_DIR / "customer_value_concentration.csv",

        index=False

    )

    print("\nCUSTOMER VALUE CONCENTRATION")
    print(results.round(2).to_string(index=False))


# 8. ACTUAL VS PREDICTED VISUALIZATION

def plot_predictions(df):

    actual = np.log1p(df[TARGET])

    predicted = np.log1p(
        df["predicted_spending_90d"]
    )

    plt.figure(figsize=(9, 7))

    plt.scatter(

        actual,

        predicted,

        alpha=0.35,

        s=15

    )

    maximum = max(
        actual.max(), predicted.max()
    )

    plt.plot(

        [0, maximum],

        [0, maximum],

        linestyle="--",

        color="red",

        label="Perfect prediction"

    )

    plt.title("Customer Value: Actual vs Predicted")

    plt.xlabel("Log Actual 90-Day Spending")

    plt.ylabel("Log Predicted 90-Day Spending")

    plt.legend()

    plt.tight_layout()

    plt.savefig(

        FIGURE_DIR / "clv_actual_vs_predicted.png",

        dpi=300

    )

    plt.close()


# 9. MASTER CLV PIPELINE

def run_clv_pipeline():

    train, validation, test, features = prepare_data()

    best_name, model = train_models(
        train, validation, features
    )

    predictions = test_model(
        best_name, model, test, features
    )

    analyze_value_segments(predictions)

    plot_predictions(predictions)

    joblib.dump(

        {
            "model": model,

            "model_name": best_name,

            "features": features,

            "target": TARGET,

            "prediction_horizon_days": 90
        },

        MODEL_DIR / "clv_model.joblib"

    )

    print("\nCLV prediction completed successfully.")


if __name__ == "__main__":
    run_clv_pipeline()