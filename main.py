from src.data_loader import load_data
from src.eda import (
    explore_structure,
    explore_features,
    explore_data_quality,
    explore_conflicting_duplicates,
    explore_class_distribution,
    explore_descriptive_statistics,
    explore_outlieurs,
    explore_correlations,
    explore_high_correlations,
    explore_feature_variability
)


def main():
    X , y = load_data()
    
    #explore_structure(X,y)

    #explore_features(X)

    #explore_data_quality(X,y)
    
    #explore_conflicting_duplicates(X,y)

    #explore_class_distribution(y)

    #explore_descriptive_statistics(X)

    #explore_outlieurs(X)
    
    #explore_correlations(X)

    #explore_high_correlations(X)

    explore_feature_variability(X)

if __name__ == "__main__":
    main()
