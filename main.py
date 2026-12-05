from src.data_loader import load_data
from src.preprocessing import clean_data, split_data
from src.models import get_models
from src.evaluation import evaluate_models
from src.feature_selection import run_feature_selection
from src.pca import run_pca
from src.benchmark import run_benchmark
from src.interpretability import analyze_interpretability


def main():

    X, y = load_data()

    X, y = clean_data(X, y)

    X_train, X_test, y_train, y_test = split_data(X, y)

    # Phase 4: Baseline
    evaluate_models(
        get_models(),
        X_train,
        y_train,
        approach="baseline"
    )

    # Phase 5: Feature Selection
    run_feature_selection(X_train, y_train)

    # Phase 6: PCA
    run_pca(X_train, y_train)

    # Phase 7: Final benchmark
    run_benchmark(
        X_train, X_test,
        y_train, y_test
    )

    # Interpretability
    analyze_interpretability()


if __name__ == "__main__":
    main()