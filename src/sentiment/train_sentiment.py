from pathlib import Path

import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import GroupShuffleSplit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report,
    accuracy_score,
    ConfusionMatrixDisplay
)

ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = ROOT / "reports/sentiment"
MODEL_DIR = ROOT / "models/sentiment"
FIGURE_DIR = ROOT / "reports/figures"

for directory in [REPORT_DIR, MODEL_DIR, FIGURE_DIR]:
    directory.mkdir(parents=True, exist_ok=True)


def run_sentiment():

    df = pd.read_parquet(
        ROOT / "data/processed/reviews.parquet"
    )

    df = df[
        df["has_review_text"]
        & (~df["is_duplicate"])
        & df["sentiment"].isin([
            "positive", "negative", "neutral"
        ])
    ].copy()

    # Prevent identical review text crossing splits

    df["text"] = (
        df["review_text"]
        .str.lower()
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )

    df = df[df["text"].ne("")]

    consistent = (
        df.groupby("text")["sentiment"]
        .transform("nunique") == 1
    )

    df = df[consistent].drop_duplicates("text")

    X = df["text"]
    y = df["sentiment"]

    # Keep products separate across train and test

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=42
    )

    train_idx, test_idx = next(
        splitter.split(
            X, y, groups=df["product_name"]
        )
    )

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    print(f"Training reviews: {len(X_train):,}")
    print(f"Testing reviews: {len(X_test):,}")

    model = Pipeline([

        ("tfidf", TfidfVectorizer(
            max_features=50000,
            ngram_range=(1, 2),
            min_df=3,
            sublinear_tf=True
        )),

        ("classifier", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        ))

    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    print("\nSENTIMENT MODEL RESULTS")

    print("Accuracy:", accuracy_score(y_test, predictions))

    print(classification_report(
        y_test, predictions, zero_division=0
    ))

    report = classification_report(

        y_test,

        predictions,

        output_dict=True,

        zero_division=0

    )

    pd.DataFrame(report).transpose().to_csv(
        REPORT_DIR / "sentiment_metrics.csv"
    )

    joblib.dump(
        model,
        MODEL_DIR / "sentiment_model.joblib"
    )

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        predictions,
        cmap="Blues",
        normalize="true"
    )

    plt.title("Sentiment Classification")
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "sentiment_confusion_matrix.png",
        dpi=200
    )

    plt.close()

    print("\nSentiment analysis completed successfully.")


if __name__ == "__main__":
    run_sentiment()