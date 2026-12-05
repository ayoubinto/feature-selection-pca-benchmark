import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from src.models import get_models
from src.evaluation import evaluate_models


def analyze_explained_variance(X_train):

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X_train)

    pca = PCA(svd_solver="full")

    pca.fit(X_scaled)

    explained_variance = pca.explained_variance_ratio_

    cumulative_variance = np.cumsum(
        explained_variance
    )

    results = pd.DataFrame({
        "component": np.arange(
            1, len(explained_variance) + 1
        ),
        "explained_variance": explained_variance,
        "cumulative_variance": cumulative_variance
    })

    Path("results/metrics").mkdir(
        parents=True, exist_ok=True
    )

    Path("results/figures").mkdir(
        parents=True, exist_ok=True
    )

    results.to_csv(
        "results/metrics/pca_explained_variance.csv",
        index=False
    )

    print("\n--- PCA EXPLAINED VARIANCE ---")

    for threshold in [0.80, 0.90, 0.95, 0.99]:

        n_components = (
            np.searchsorted(
                cumulative_variance,
                threshold
            ) + 1
        )

        print(
            f"{threshold:.0%} variance : "
            f"{n_components} components"
        )

    for k in [10, 20, 40]:

        print(
            f"{k} components : "
            f"{cumulative_variance[k-1]:.2%} variance"
        )

    plt.figure(figsize=(10, 6))

    plt.plot(
        results["component"],
        cumulative_variance * 100,
        marker="o",
        markersize=3
    )

    for threshold in [80, 90, 95]:

        plt.axhline(
            y=threshold,
            linestyle="--",
            label=f"{threshold}% variance"
        )

    plt.xlabel("Number of Components")
    plt.ylabel("Cumulative Explained Variance (%)")
    plt.title("PCA - Cumulative Explained Variance")

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        "results/figures/pca_explained_variance.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

    return results

def get_pca_models(n_components):

    baseline_models = get_models()

    models = {}

    for name, model in baseline_models.items():

        if name == "Dummy Classifier":
            continue

        classifier = clone(
            model.named_steps["classifier"]
        )

        models[name] = Pipeline([
            ("scaler", StandardScaler()),

            ("pca", PCA(
                n_components=n_components,
                svd_solver="full"
            )),

            ("classifier", classifier)
        ])

    return models

def run_pca(X_train, y_train):

    variance_results = analyze_explained_variance(
        X_train
    )

    component_counts = [10, 20, 40]

    all_results = []

    for k in component_counts:

        print(f"\nPCA | Components: {k}")

        models = get_pca_models(k)

        results = evaluate_models(
            models,
            X_train,
            y_train,
            approach=f"pca_{k}"
        )

        results["n_components"] = k

        results["explained_variance"] = (
            variance_results.loc[
                k - 1, "cumulative_variance"
            ]
        )

        all_results.append(results)

    final_results = pd.concat(
        all_results,
        ignore_index=True
    )

    final_results = final_results.sort_values(
        by="f1",
        ascending=False
    )

    final_results.to_csv(
        "results/metrics/pca_results.csv",
        index=False
    )

    # Best PCA configuration per classifier

    best_results = final_results.drop_duplicates(
        subset="model"
    ).copy()

    # Load baseline results

    baseline = pd.read_csv(
        "results/metrics/baseline_results.csv"
    )

    baseline = baseline[["model", "f1"]].rename(
        columns={"f1": "baseline_f1"}
    )

    best_results = best_results.merge(
        baseline,
        on="model"
    )

    best_results["f1_difference_pp"] = (
        best_results["f1"] -
        best_results["baseline_f1"]
    ) * 100

    best_results.to_csv(
        "results/metrics/best_pca_results.csv",
        index=False
    )

    columns = [
        "model",
        "n_components",
        "explained_variance",
        "baseline_f1",
        "f1",
        "f1_difference_pp"
    ]

    print("\n--- BEST PCA RESULTS ---")

    print(
        best_results[columns]
        .round(4)
        .to_string(index=False)
    )

    return final_results