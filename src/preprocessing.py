import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

def clean_data(X, y):

    df = pd.concat([X, y], axis=1)

    initial_count = len(df)

    # Suppression des doublons complets
    df = df.drop_duplicates()

    removed_duplicates = initial_count - len(df)

    # Identification des observations contradictoires
    conflicts = df.duplicated(
        subset=X.columns.tolist(),
        keep=False
    )

    removed_conflicts = conflicts.sum()

    # Suppression des observations contradictoires
    df = df.loc[~conflicts].reset_index(drop=True)

    X_clean = df[X.columns]
    y_clean = df["Class"]

    print("\n--- Nettoyage des données ---")
    print("Observations initiales :", initial_count)
    print("Doublons supprimés :", removed_duplicates)
    print("Conflits supprimés :", removed_conflicts)
    print("Dimensions X :", X_clean.shape)
    print("Dimensions y :", y_clean.shape)

    return X_clean, y_clean


def split_data(X, y):

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("\n--- Séparation Train/Test ---")
    print("X_train :", X_train.shape)
    print("X_test :", X_test.shape)
    print("y_train :", y_train.shape)
    print("y_test :", y_test.shape)

    print("\n--- Distribution Train (%) ---")
    print(y_train.value_counts(normalize=True) * 100)

    print("\n--- Distribution Test (%) ---")
    print(y_test.value_counts(normalize=True) * 100)

    return X_train, X_test, y_train, y_test


def build_pipeline(model, scale=True):

    return Pipeline([
        ("scaler", StandardScaler() if scale else "passthrough"),
        ("classifier", model)
    ])