import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

def explore_structure(X,y):
    print("\n---------Dimensions---------")
    print("X : ",X.shape)
    print("Y : ",y.shape)

    print("\n---------Première observations---------")
    print(X.head())

    print("\n---------Informations Générales---------")
    X.info()

    print("\n---------Noms des variables---------")
    print(X.columns.tolist())

    print("\n---------Variable cible---------")
    print(y.head())


def explore_features(X):

    word_features = [
        col for col in X.columns
        if col.startswith("word_freq_")
    ]

    char_features = [
        col for col in X.columns
        if col.startswith("char_freq_")
    ]

    capital_features = [
        col for col in X.columns
        if col.startswith("capital_run_length_")
    ]


    print("\n------------Familles de variables------------")

    print("Word Features : ",len(word_features))
    print("Character Features : ",len(char_features))
    print("Capital Features : ",len(capital_features))


def explore_data_quality(X,y):
    
    print("\n----------Valeurs Manquantes----------")
    
    print("Valeurs manquantes X : ",X.isnull().sum().sum())
    print("Valeurs manquantes Y : ",y.isnull().sum().sum())

    print("\n----------Doublons----------")

    df = pd.concat([X,y],axis=1)

    print("Doublons dans X : ",X.duplicated().sum())
    print("Doublons complets : ",df.duplicated().sum())


def explore_conflicting_duplicates(X,y):

    df = pd.concat([X,y],axis=1)

    df_unique = df.drop_duplicates()

    conflicts = df_unique[
        df_unique.duplicated(
            subset=X.columns.tolist(),
            keep=False
        )
    ]

    print("\n--- Doublons contradictoires ---")

    print("Nombre d'observations : ",len(conflicts))

    print(conflicts)

def explore_class_distribution(y):

    print("\n------------Distribution des classes------------")

    print(y["Class"].value_counts())

    print("\n------------Distribution en pourcentage------------")

    print(y["Class"].value_counts(normalize=True) * 100)

    sns.countplot(data=y,x="Class")

    plt.title("Class Distribution")
    plt.xlabel("Class (0: Non Spam, 1: Spam)")
    plt.ylabel("Number of Emails")
    plt.savefig(
        'results/figures/class_distribution.png',
        dpi=150,
        bbox_inches="tight"
    )
    plt.show()

def explore_descriptive_statistics(X):
    print("\n---------------Statistiques descriptives---------------")
    statistics = X.describe().T
    print(statistics)
    statistics.to_csv(
        "results/metrics/descriptive_statistics.csv"
    )

def explore_outlieurs(X):
    Q1 = X.quantile(0.25)
    Q3 = X.quantile(0.75)

    IQR = Q3 - Q1

    valide_features = IQR[IQR > 0].index
    zero_iqr_features = IQR[IQR == 0].index

    print("\n----Analyse IQR----")

    print("Variables avec IQR positif : ",len(valide_features))
    print("Variables avec IQR nul : ",len(zero_iqr_features))

    X_valid = X[valide_features]

    lower = Q1[valide_features] - 1.5 * IQR[valide_features]

    upper = Q3[valide_features] + 1.5 * IQR[valide_features]

    outliers = (X_valid < lower) | (X_valid > upper)

    results = pd.DataFrame({
        "outlier_count": outliers.sum(),
        "outlier_percentage": outliers.mean() * 100
    })


    results = results.sort_values(
        by="outlier_count",
        ascending=False
    )

    print("\n-----Valeurs aberrantes------")

    print(results)

    results.to_csv("results/metrics/outliers.csv")

def explore_correlations(X):

    correlation_matrix = X.corr(method="pearson")

    print("\n-----------------Matrice de corrélation-----------------")
    print(correlation_matrix.shape)

    correlation_matrix.to_csv(
        "results/metrics/correlation_matrix.csv"
    )

    plt.figure(figsize=(20,16))

    sns.heatmap(
        correlation_matrix,
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        center=0
    )

    plt.title("Feature Correlation Matrix")

    plt.tight_layout()

    plt.savefig(
        "results/figures/correlation_matrix.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.show()
    plt.close()

def explore_high_correlations(X,threshold=0.8):

    corr_matrix = X.corr(method="pearson")

    pairs = []

    for i in range(len(corr_matrix.columns)):
        
        for j in range(i+1, len(corr_matrix.columns)):
            
            correlation = corr_matrix.iloc[i,j]

            if abs(correlation) >= threshold:

                pairs.append({
                    "feature_1" : corr_matrix.columns[i],
                    "feature_2" : corr_matrix.columns[j],
                    "correlation" : correlation,
                    "absolute_correlation" : abs(correlation)
                })
    results = pd.DataFrame(pairs,columns=[
        "feature_1",
        "feature_2",
        "correlation",
        "absolute_correlation"
    ])

    results = results.sort_values(
        by="absolute_correlation",
        ascending=False
    )

    print("\n--- Fortes corrélations ---")

    print("Nombre de paires : ",len(results))
    print(results.to_string(index=False))
    results.to_csv(
        "results/metrics/high_correlations.csv",
        index=False
    )

def explore_feature_variability(X):

    results = pd.DataFrame({
        "unique_values" : X.nunique(),
        "variance" : X.var(ddof=0),
        "zero_percentage" : (X==0).mean() * 100
    })

    constant_features = results[
        results["unique_values"] == 1
    ]

    sparse_features = results[
        results["zero_percentage"] >= 95
    ]

    print("\n--- Variables constantes ---")
    print("Nombre : ",len(constant_features))
    print(constant_features)
    print("\n--- Variables avec au moins 95% de zéros ---")
    print("Nombre :", len(sparse_features))
    print(sparse_features)

    results = results.sort_values(
        by="variance",
        ascending=True
    )

    results.to_csv(
        "results/metrics/feature_variability.csv"
    )