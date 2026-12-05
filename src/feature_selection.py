import numpy as np
import pandas as pd

from functools import partial

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.feature_selection import (
    SelectKBest,
    f_classif,
    mutual_info_classif,
    RFE,
    SelectFromModel
)

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from src.models import get_models
from src.evaluation import evaluate_models


def create_selector(method, k):

    if method == "anova":

        return SelectKBest(
            score_func=f_classif,
            k=k
        )

    elif method == "mutual_information":

        return SelectKBest(
            score_func=partial(
                mutual_info_classif,
                random_state=42
            ),
            k=k
        )

    elif method == "rfe":

        estimator = Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                max_iter=2000,
                random_state=42
            ))
        ])

        return RFE(
            estimator=estimator,
            n_features_to_select=k,
            step=0.2,
            importance_getter="named_steps.classifier.coef_"
        )

    elif method == "random_forest_importance":

        return SelectFromModel(
            estimator=RandomForestClassifier(
                n_estimators=100,
                random_state=42,
                n_jobs=1
            ),
            threshold=-np.inf,
            max_features=k
        )

    else:
        raise ValueError(f"Unknown method: {method}")


def get_feature_selection_models(method, k):

    baseline_models = get_models()

    models = {}

    for name, model in baseline_models.items():

        if name == "Dummy Classifier":
            continue

        models[name] = Pipeline([
            ("selector", create_selector(method, k)),
            *clone(model).steps
        ])

    return models

def run_feature_selection(X_train, y_train):

    methods = [
        "anova",
        "mutual_information",
        "rfe",
        "random_forest_importance"
    ]

    feature_counts = [10, 20, 40]

    all_results = []

    for method in methods:

        for k in feature_counts:

            print(f"\nMethod: {method} | Features: {k}")

            models = get_feature_selection_models(
                method, k
            )

            results = evaluate_models(
                models,
                X_train,
                y_train,
                approach=f"{method}_{k}"
            )

            results["selection_method"] = method
            results["n_features"] = k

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
        "results/metrics/feature_selection_results.csv",
        index=False
    )

    # Best configuration for each classifier
    best_results = final_results.drop_duplicates(
        subset="model"
    ).copy()

    # Comparison with baseline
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
        "results/metrics/best_feature_selection.csv",
        index=False
    )

    columns = [
        "model",
        "selection_method",
        "n_features",
        "baseline_f1",
        "f1",
        "f1_difference_pp"
    ]

    print("\n--- BEST FEATURE SELECTION RESULTS ---")

    print(
        best_results[columns]
        .round(4)
        .to_string(index=False)
    )

    return final_results