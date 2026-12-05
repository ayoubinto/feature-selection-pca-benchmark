from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

from xgboost import XGBClassifier

from src.preprocessing import build_pipeline

def get_models():

    models = {
        "Dummy Classifier": build_pipeline(
            DummyClassifier(strategy="most_frequent"),
            scale=False
        ),

        "Logistic Regression": build_pipeline(
            LogisticRegression(
                max_iter=2000,
                random_state=42
            ),
            scale=True
        ),

        "KNN": build_pipeline(
            KNeighborsClassifier(n_neighbors=5),
            scale=True
        ),

        "SVM": build_pipeline(
            SVC(kernel="rbf", C=1.0),
            scale=True
        ),

        "Random Forest": build_pipeline(
            RandomForestClassifier(
                n_estimators=100,
                random_state=42,
                n_jobs=1
            ),
            scale=False
        ),

        "XGBoost": build_pipeline(
            XGBClassifier(
                n_estimators=100,
                random_state=42,
                eval_metric="logloss",
                n_jobs=1
            ),
            scale=False
        )
    }

    return models