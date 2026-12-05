import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from time import perf_counter

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

from src.models import get_models
from src.feature_selection import get_feature_selection_models
from src.pca import get_pca_models


def run_benchmark(X_train, X_test, y_train, y_test):

    metrics_dir = Path("results/metrics")
    figures_dir = Path("results/figures")

    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    baseline = pd.read_csv(
        metrics_dir / "baseline_results.csv"
    )

    feature_selection = pd.read_csv(
        metrics_dir / "best_feature_selection.csv"
    )

    pca_results = pd.read_csv(
        metrics_dir / "best_pca_results.csv"
    )

    baseline_models = get_models()

    configurations = []

    # 1. Baseline configurations

    for _, row in baseline.iterrows():

        name = row["model"]

        if name == "Dummy Classifier":
            continue

        configurations.append({
            "model": name,
            "approach": "Baseline",
            "method": "all_features",
            "dimensions": X_train.shape[1],
            "cv_f1": row["f1"],
            "pipeline": baseline_models[name]
        })

    # 2. Feature Selection configurations

    for _, row in feature_selection.iterrows():

        name = row["model"]
        method = row["selection_method"]
        k = int(row["n_features"])

        models = get_feature_selection_models(method, k)

        configurations.append({
            "model": name,
            "approach": "Feature Selection",
            "method": method,
            "dimensions": k,
            "cv_f1": row["f1"],
            "pipeline": models[name]
        })

    # 3. PCA configurations

    for _, row in pca_results.iterrows():

        name = row["model"]
        k = int(row["n_components"])

        models = get_pca_models(k)

        configurations.append({
            "model": name,
            "approach": "PCA",
            "method": "pca",
            "dimensions": k,
            "cv_f1": row["f1"],
            "pipeline": models[name]
        })

    # Select the winner BEFORE test evaluation

    winner = max(
        configurations,
        key=lambda config: config["cv_f1"]
    )

    print("\n--- CV SELECTED WINNER ---")
    print(winner["model"])
    print(winner["approach"])
    print(winner["method"])
    print("Dimensions:", winner["dimensions"])

    results = []
    selected_features = []
    pca_weights = []

    # 4. Final test evaluation

    for config in configurations:

        pipeline = config["pipeline"]

        print(
            f"\nEvaluating: {config['model']} "
            f"| {config['approach']}"
        )

        start = perf_counter()

        pipeline.fit(X_train, y_train)

        fit_time = perf_counter() - start

        start = perf_counter()

        y_pred = pipeline.predict(X_test)

        predict_time = perf_counter() - start

        if hasattr(pipeline, "predict_proba"):

            y_score = pipeline.predict_proba(X_test)[:, 1]

        else:

            y_score = pipeline.decision_function(X_test)

        tn, fp, fn, tp = confusion_matrix(
            y_test, y_pred, labels=[0, 1]
        ).ravel()

        results.append({
            "model": config["model"],
            "approach": config["approach"],
            "method": config["method"],
            "dimensions": config["dimensions"],

            "reduction_pct": (
                1 - config["dimensions"] / X_train.shape[1]
            ) * 100,

            "cv_selected_winner": config is winner,

            "cv_f1": config["cv_f1"],

            "test_accuracy": accuracy_score(
                y_test, y_pred
            ),

            "test_precision": precision_score(
                y_test, y_pred, zero_division=0
            ),

            "test_recall": recall_score(
                y_test, y_pred, zero_division=0
            ),

            "test_f1": f1_score(
                y_test, y_pred, zero_division=0
            ),

            "test_roc_auc": roc_auc_score(
                y_test, y_score
            ),

            "fit_time": fit_time,
            "predict_time": predict_time,

            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp
        })

        # 5. Extract selected original features

        if config["approach"] == "Feature Selection":

            selector = pipeline.named_steps["selector"]

            features = X_train.columns[
                selector.get_support()
            ]

            for feature in features:

                selected_features.append({
                    "model": config["model"],
                    "method": config["method"],
                    "feature": feature
                })

        # 6. Extract PCA coefficients

        if config["approach"] == "PCA":

            pca = pipeline.named_steps["pca"]

            for i, component in enumerate(pca.components_):

                for feature, weight in zip(
                    X_train.columns, component
                ):

                    pca_weights.append({
                        "model": config["model"],
                        "component": f"PC{i + 1}",
                        "feature": feature,
                        "weight": weight,
                        "absolute_weight": abs(weight)
                    })

    # 7. Save results

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        metrics_dir / "final_benchmark.csv",
        index=False
    )

    pd.DataFrame(selected_features).to_csv(
        metrics_dir / "selected_features.csv",
        index=False
    )

    pd.DataFrame(pca_weights).to_csv(
        metrics_dir / "pca_component_weights.csv",
        index=False
    )

    print("\n--- FINAL TEST RESULTS ---")

    columns = [
        "model", "approach", "dimensions",
        "cv_f1", "test_accuracy",
        "test_precision", "test_recall",
        "test_f1", "test_roc_auc"
    ]

    print(
        results_df[columns]
        .round(4)
        .to_string(index=False)
    )

    print("\n--- SELECTED MODEL TEST RESULTS ---")

    print(
        results_df[
            results_df["cv_selected_winner"]
        ].round(4).to_string(index=False)
    )

    plot_benchmark(results_df)

    return results_df


def plot_benchmark(results):

    metrics = {
        "test_f1": "F1-Score",
        "test_accuracy": "Accuracy",
        "test_roc_auc": "ROC-AUC",
        "dimensions": "Number of Dimensions",
        "fit_time": "Training Time (s)",
        "predict_time": "Prediction Time (s)"
    }

    for metric, title in metrics.items():

        comparison = results.pivot(
            index="model",
            columns="approach",
            values=metric
        )

        comparison = comparison[
            ["Baseline", "Feature Selection", "PCA"]
        ]

        ax = comparison.plot(
            kind="bar",
            figsize=(12, 6),
            width=0.75,
            rot=15
        )

        ax.set_title(f"Benchmark - {title}")
        ax.set_ylabel(title)
        ax.set_xlabel("Machine Learning Models")

        if metric.startswith("test_"):
            ax.set_ylim(0, 1)

        ax.grid(axis="y", alpha=0.3)

        for container in ax.containers:

            ax.bar_label(
                container,
                fmt="%.3f" if metric != "dimensions" else "%.0f",
                fontsize=8,
                padding=2
            )

        plt.tight_layout()

        plt.savefig(
            f"results/figures/benchmark_{metric}.png",
            dpi=200,
            bbox_inches="tight"
        )

        plt.close()