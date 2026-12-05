import pandas as pd

from pathlib import Path

from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate
)

from sklearn.metrics import (
    make_scorer,
    precision_score,
    recall_score,
    f1_score
)


def evaluate_models(
    models,
    X_train,
    y_train,
    approach="baseline"
):

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    scoring = {
        "accuracy": "accuracy",

        "precision": make_scorer(
            precision_score,
            zero_division=0
        ),

        "recall": make_scorer(
            recall_score,
            zero_division=0
        ),

        "f1": make_scorer(
            f1_score,
            zero_division=0
        ),

        "roc_auc": "roc_auc"
    }

    results = []

    for name, model in models.items():

        print(f"\nEvaluating: {name}")

        scores = cross_validate(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
            error_score="raise"
        )

        results.append({
            "model": name,
            "approach": approach,
            "accuracy": scores["test_accuracy"].mean(),
            "precision": scores["test_precision"].mean(),
            "recall": scores["test_recall"].mean(),
            "f1": scores["test_f1"].mean(),
            "f1_std": scores["test_f1"].std(),
            "roc_auc": scores["test_roc_auc"].mean(),
            "fit_time": scores["fit_time"].mean(),
            "score_time": scores["score_time"].mean()
        })

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="f1",
        ascending=False
    ).reset_index(drop=True)

    print(f"\n--- {approach.upper()} RESULTS ---")

    print(results_df.round(4).to_string(index=False))

    Path("results/metrics").mkdir(
        parents=True,
        exist_ok=True
    )

    results_df.to_csv(
        f"results/metrics/{approach}_results.csv",
        index=False
    )

    return results_df