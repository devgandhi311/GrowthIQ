from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)
from sklearn.decomposition import PCA


ROOT_DIR = Path(__file__).resolve().parents[2]

FEATURE_PATH = ROOT_DIR / "data/features/customer_features.parquet"

REPORT_DIR = ROOT_DIR / "reports/segmentation"
MODEL_DIR = ROOT_DIR / "models/segmentation"
FIGURE_DIR = ROOT_DIR / "reports/figures"

for directory in [REPORT_DIR, MODEL_DIR, FIGURE_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

FEATURES = [
    "recency",
    "frequency",
    "monetary"
]


# 1. LOAD CUSTOMER FEATURES

def load_features():

    df = pd.read_parquet(FEATURE_PATH)

    df["snapshot_date"] = pd.to_datetime(
        df["snapshot_date"]
    )

    return df


# 2. PREPARE CHRONOLOGICAL DATASETS

def prepare_datasets(df):

    train = df[df["split"] == "train"].copy()

    # Use the most recent training snapshot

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


# 3. BUILD CLUSTERING PIPELINE

def build_pipeline(k):

    return Pipeline([

        ("log_transform",
         FunctionTransformer(np.log1p)),

        ("scaler",
         StandardScaler()),

        ("kmeans",
         KMeans(
             n_clusters=k,
             n_init=20,
             random_state=RANDOM_STATE
         ))

    ])


# 4. EVALUATE CLUSTER QUALITY

def evaluate_clusters(model, df):

    X = model[:-1].transform(df[FEATURES])

    labels = model.predict(df[FEATURES])

    if len(np.unique(labels)) < 2:
        raise ValueError("Insufficient distinct clusters")

    return {

        "silhouette_score": silhouette_score(
            X,
            labels,
            sample_size=min(2000, len(X)),
            random_state=RANDOM_STATE
        ),

        "davies_bouldin_score":
            davies_bouldin_score(X, labels),

        "calinski_harabasz_score":
            calinski_harabasz_score(X, labels),

        "smallest_cluster_pct":
            pd.Series(labels)
            .value_counts(normalize=True)
            .min() * 100

    }


# 5. SELECT OPTIMAL NUMBER OF CLUSTERS

def select_best_model(train, validation):

    results = []
    models = {}

    for k in range(2, 9):

        model = build_pipeline(k)

        model.fit(train[FEATURES])

        metrics = evaluate_clusters(
            model,
            validation
        )

        metrics["k"] = k

        results.append(metrics)
        models[k] = model

    results = pd.DataFrame(results)

    results = results.sort_values(
        "silhouette_score",
        ascending=False
    )

    results.to_csv(
        REPORT_DIR / "cluster_evaluation.csv",
        index=False
    )

    print("\nCLUSTER EVALUATION")
    print(results.round(4).to_string(index=False))

    best_k = int(results.iloc[0]["k"])

    print(f"\nSelected number of clusters: {best_k}")

    return models[best_k], results


# 6. ASSIGN CUSTOMER CLUSTERS

def assign_clusters(model, df):

    df = df.copy()

    df["cluster"] = model.predict(df[FEATURES])

    return df


# 7. GENERATE CUSTOMER CLUSTER PROFILES

def profile_clusters(df):

    profile = (
        df.groupby("cluster")
        .agg(
            customers=("customer_id", "nunique"),

            median_recency=("recency", "median"),

            median_frequency=("frequency", "median"),

            median_monetary=("monetary", "median"),

            mean_monetary=("monetary", "mean"),

            total_spending=("monetary", "sum"),

            avg_order_value=("avg_order_value", "mean"),

            avg_recent_orders=("orders_90d", "mean"),

            avg_recent_spending=("spending_90d", "mean")
        )
        .reset_index()
    )

    profile["customer_share_pct"] = (
        profile["customers"]
        / profile["customers"].sum()
        * 100
    )

    profile["spending_share_pct"] = (
        profile["total_spending"]
        / profile["total_spending"].sum()
        * 100
    )

    return profile.round(2)


# 8. RULE-BASED RFM SCORING

def rfm_baseline(train, df):

    df = df.copy()

    for feature, prefix in [
        ("recency", "R"),
        ("frequency", "F"),
        ("monetary", "M")
    ]:

        # Fit thresholds using training data only

        thresholds = train[feature].quantile(
            [0.2, 0.4, 0.6, 0.8]
        ).to_numpy()

        scores = np.searchsorted(
            thresholds,
            df[feature].to_numpy(),
            side="left"
        ) + 1

        if feature == "recency":
            scores = 6 - scores

        df[f"{prefix}_score"] = scores

    df["rfm_score"] = (
        df["R_score"]
        + df["F_score"]
        + df["M_score"]
    )

    return df


# 9. PCA CLUSTER VISUALIZATION

def plot_clusters(model, train, test):

    train_X = model[:-1].transform(
        train[FEATURES]
    )

    test_X = model[:-1].transform(
        test[FEATURES]
    )

    pca = PCA(n_components=2)

    pca.fit(train_X)

    coordinates = pca.transform(test_X)

    plot_df = pd.DataFrame({

        "PC1": coordinates[:, 0],

        "PC2": coordinates[:, 1],

        "cluster": test["cluster"].astype(str).to_numpy()

    })

    plt.figure(figsize=(11, 7))

    sns.scatterplot(
        data=plot_df,
        x="PC1",
        y="PC2",
        hue="cluster",
        palette="tab10",
        alpha=0.65
    )

    plt.title("Customer Segmentation - PCA")

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "customer_clusters.png",
        dpi=300
    )

    plt.close()


# 10. CLUSTER SELECTION VISUALIZATION

def plot_evaluation(results):

    results = results.sort_values("k")

    plt.figure(figsize=(9, 5))

    sns.lineplot(
        data=results,
        x="k",
        y="silhouette_score",
        marker="o"
    )

    plt.title("Optimal Number of Customer Clusters")

    plt.xlabel("Number of Clusters")

    plt.ylabel("Validation Silhouette Score")

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "cluster_selection.png",
        dpi=300
    )

    plt.close()


# 11. MASTER SEGMENTATION PIPELINE

def run_segmentation():

    df = load_features()

    train, validation, test = prepare_datasets(df)

    print(f"Training customers: {len(train):,}")
    print(f"Validation customers: {len(validation):,}")
    print(f"Test customers: {len(test):,}")

    model, results = select_best_model(
        train,
        validation
    )

    test = assign_clusters(model, test)

    test = rfm_baseline(train, test)

    profile = profile_clusters(test)

    test_metrics = evaluate_clusters(model, test)

    print("\nTEST CLUSTER METRICS")
    print(test_metrics)

    print("\nCUSTOMER CLUSTER PROFILES")
    print(profile.to_string(index=False))

    profile.to_csv(
        REPORT_DIR / "cluster_profiles.csv",
        index=False
    )

    pd.DataFrame([test_metrics]).to_csv(
        REPORT_DIR / "test_cluster_metrics.csv",
        index=False
    )

    output_columns = [
        "customer_id",
        "snapshot_date",
        "recency",
        "frequency",
        "monetary",
        "cluster",
        "R_score",
        "F_score",
        "M_score",
        "rfm_score"
    ]

    test[output_columns].to_parquet(
        ROOT_DIR / "data/features/customer_segments.parquet",
        index=False
    )

    joblib.dump(
        model,
        MODEL_DIR / "rfm_kmeans_pipeline.joblib"
    )

    plot_clusters(model, train, test)

    plot_evaluation(results)

    print("\nCustomer segmentation completed successfully.")


if __name__ == "__main__":
    run_segmentation()