import pandas as pd


def analyze_interpretability():

    features = pd.read_csv(
        "results/metrics/selected_features.csv"
    )

    weights = pd.read_csv(
        "results/metrics/pca_component_weights.csv"
    )

    # Features selected for XGBoost
    selected = features[
        features["model"] == "XGBoost"
    ]

    print("\n--- XGBOOST SELECTED FEATURES ---")

    print(selected["feature"].to_string(index=False))

    # Variables excluded by Feature Selection
    original_features = weights[
        "feature"
    ].unique()

    removed = [
        feature for feature in original_features
        if feature not in selected["feature"].values
    ]

    print("\n--- REMOVED FEATURES ---")

    print(removed)

    # Analyze the first three principal components
    print("\n--- PCA INTERPRETABILITY ---")

    pca_weights = weights[
        weights["model"] == "XGBoost"
    ]

    for component in ["PC1", "PC2", "PC3"]:

        top_features = pca_weights[
            pca_weights["component"] == component
        ].nlargest(5, "absolute_weight")

        print(f"\n--- {component} ---")

        print(
            top_features[
                ["feature", "weight"]
            ].to_string(index=False)
        )