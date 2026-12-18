from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestCentroid
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)

ROOT_DIR = Path(__file__).resolve().parents[2]

FEATURE_PATH = (
    ROOT_DIR / "data/features/customer_features.parquet"
)

REPORT_DIR = ROOT_DIR / "reports/segmentation"
FIGURE_DIR = ROOT_DIR / "reports/figures"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

FEATURES = [
    "recency",
    "frequency",
    "monetary"
]


# 1. Prepare datasets

def prepare_data():

    df = pd.read_parquet(FEATURE_PATH)

    train = df[df["split"] == "train"].copy()

    train = train[
        train["snapshot_date"] ==
        train["snapshot_date"].max()
    ]

    validation = df[
        df["split"] == "validation"
    ].copy()

    scaler = StandardScaler()

    X_train = scaler.fit_transform(
        np.log1p(train[FEATURES])
    )

    X_validation = scaler.transform(
        np.log1p(validation[FEATURES])
    )

    return X_train, X_validation


# 2. Train clustering algorithms

def train_model(name, k, X_train, X_validation):

    if name == "KMeans":

        model = KMeans(
            n_clusters=k,
            n_init=20,
            random_state=RANDOM_STATE
        )

        model.fit(X_train)

        labels = model.predict(X_validation)

    elif name == "GMM":

        model = GaussianMixture(
            n_components=k,
            covariance_type="full",
            n_init=5,
            reg_covar=1e-6,
            random_state=RANDOM_STATE
        )

        model.fit(X_train)

        labels = model.predict(X_validation)

    elif name == "Agglomerative":

        model = AgglomerativeClustering(
            n_clusters=k,
            linkage="ward"
        )

        train_labels = model.fit_predict(X_train)

        # Assign validation observations using
        # nearest training-cluster centroids

        classifier = NearestCentroid()

        classifier.fit(X_train, train_labels)

        labels = classifier.predict(X_validation)

    else:
        raise ValueError("Unknown algorithm")

    return labels


# 3. Evaluate models

def evaluate_model(X, labels):

    if len(np.unique(labels)) < 2:
        return None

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
            .min() * 100,

        "observed_clusters":
            len(np.unique(labels))

    }


# 4. Visualization

def plot_comparison(results):

    plt.figure(figsize=(11, 6))

    sns.lineplot(
        data=results,
        x="k",
        y="silhouette_score",
        hue="algorithm",
        marker="o"
    )

    plt.title("Clustering Algorithm Comparison")
    plt.xlabel("Number of Clusters")
    plt.ylabel("Validation Silhouette Score")

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "clustering_comparison.png",
        dpi=300
    )

    plt.close()


# 5. Master pipeline

def run_comparison():

    X_train, X_validation = prepare_data()

    algorithms = [
        "KMeans",
        "GMM",
        "Agglomerative"
    ]

    results = []

    for algorithm in algorithms:

        for k in range(2, 9):

            labels = train_model(
                algorithm,
                k,
                X_train,
                X_validation
            )

            metrics = evaluate_model(
                X_validation,
                labels
            )

            if metrics is None:
                continue

            metrics["algorithm"] = algorithm
            metrics["k"] = k

            results.append(metrics)

            print(
                f"{algorithm} | "
                f"K={k} | "
                f"Silhouette="
                f"{metrics['silhouette_score']:.4f}"
            )

    results = pd.DataFrame(results)

    results = results.sort_values(
        "silhouette_score",
        ascending=False
    )

    print("\nMODEL COMPARISON")
    print(results.round(4).to_string(index=False))

    eligible = results[
        (results["smallest_cluster_pct"] >= 5)
        &
        (results["observed_clusters"] == results["k"])
    ]

    if not eligible.empty:

        print("\nBEST ELIGIBLE CONFIGURATION")
        print(eligible.iloc[0])

    results.to_csv(
        REPORT_DIR / "algorithm_comparison.csv",
        index=False
    )

    plot_comparison(results)

    print("\nClustering comparison completed successfully.")


if __name__ == "__main__":
    run_comparison()