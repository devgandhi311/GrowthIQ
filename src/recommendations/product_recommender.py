from pathlib import Path

import pandas as pd
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = ROOT / "models/recommendations"
REPORT_DIR = ROOT / "reports/recommendations"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "product_recommender.joblib"


def train_recommender():

    df = pd.read_parquet(
        ROOT / "data/processed/products.parquet"
    )

    df = df[df["valid_price"]].copy()

    df = df.drop_duplicates("pid").reset_index(drop=True)

    columns = [

        "product_name",
        "brand",
        "product_category_tree",
        "description"

    ]

    for col in columns:

        df[col] = df[col].fillna("").astype(str)

    df["combined_features"] = (

        df["product_name"] + " " +

        df["brand"] + " " +

        df["product_category_tree"] + " " +

        df["description"]

    )

    vectorizer = TfidfVectorizer(

        max_features=30000,

        stop_words="english",

        ngram_range=(1, 2),

        min_df=2,

        sublinear_tf=True

    )

    X = vectorizer.fit_transform(
        df["combined_features"]
    )

    model = NearestNeighbors(

        metric="cosine",

        algorithm="brute",

        n_jobs=-1

    )

    model.fit(X)

    artifact = {

        "model": model,

        "vectorizer": vectorizer,

        "products": df[[
            "pid",
            "product_name",
            "brand",
            "discounted_price",
            "product_rating",
            "combined_features"
        ]].copy()

    }

    joblib.dump(artifact, MODEL_PATH)

    print(f"Products indexed: {len(df):,}")
    print(f"Feature matrix: {X.shape}")

    return artifact


def recommend(product_id, top_k=5, artifact=None):

    if artifact is None:

        artifact = joblib.load(MODEL_PATH)

    products = artifact["products"]

    selected = products[
        products["pid"] == product_id
    ]

    if selected.empty:

        raise ValueError("Product ID not found")

    X = artifact["vectorizer"].transform(
        selected["combined_features"]
    )

    distances, indices = artifact["model"].kneighbors(

        X,

        n_neighbors=min(top_k + 1, len(products))

    )

    results = products.iloc[
        indices[0]
    ].copy()

    results["similarity"] = 1 - distances[0]

    results = results[
        results["pid"] != product_id
    ].head(top_k)

    return results.drop(
        columns=["combined_features"]
    )


def run_recommender():

    artifact = train_recommender()

    sample = artifact["products"].iloc[0]

    print("\nSELECTED PRODUCT")

    print(sample["product_name"])

    results = recommend(
        sample["pid"],
        top_k=5,
        artifact=artifact
    )

    print("\nRECOMMENDED PRODUCTS")

    print(results.to_string(index=False))

    results.to_csv(

        REPORT_DIR / "sample_recommendations.csv",

        index=False

    )

    print("\nRecommendation system completed successfully.")


if __name__ == "__main__":
    run_recommender()