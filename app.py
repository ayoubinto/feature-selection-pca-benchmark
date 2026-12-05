"""
Interface Streamlit du projet « Feature Selection & PCA Benchmark ».

Cette interface ne modifie pas le code du projet :
- elle lit les résultats déjà produits par main.py (results/metrics, results/figures) ;
- elle réutilise les fonctions de src/ pour l'expérimentation interactive,
  sans écrire aucun fichier.

Lancement :
    streamlit run app.py
"""

from pathlib import Path
from time import perf_counter

import altair as alt
import pandas as pd
import streamlit as st

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

from src.data_loader import load_data
from src.preprocessing import clean_data, split_data
from src.models import get_models
from src.feature_selection import get_feature_selection_models
from src.pca import get_pca_models


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

ROOT = Path(__file__).parent
METRICS = ROOT / "results" / "metrics"
FIGURES = ROOT / "results" / "figures"

APPROACH_ORDER = ["Baseline", "Feature Selection", "PCA"]

METHOD_LABELS = {
    "anova": "ANOVA (F-test)",
    "mutual_information": "Information mutuelle",
    "rfe": "RFE (Régression logistique)",
    "random_forest_importance": "Importance Random Forest",
}

METRIC_LABELS = {
    "accuracy": "Accuracy",
    "precision": "Précision",
    "recall": "Rappel",
    "f1": "F1-Score",
    "roc_auc": "ROC-AUC",
}

st.set_page_config(
    page_title="Feature Selection & PCA — Spambase",
    page_icon="📧",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Chargement des données
# ---------------------------------------------------------------------------

@st.cache_data
def read_metric(name, **kwargs):
    path = METRICS / name
    if not path.exists():
        return None
    return pd.read_csv(path, **kwargs)


@st.cache_data(show_spinner="Téléchargement du dataset Spambase (UCI)…")
def get_split():
    X, y = load_data()
    X, y = clean_data(X, y)
    return split_data(X, y)


def show_figure(name, caption=None):
    path = FIGURES / name
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.info(f"Figure introuvable : `{path.relative_to(ROOT)}`")


def require(df, name):
    if df is None:
        st.warning(
            f"Le fichier `results/metrics/{name}` est absent. "
            "Lancez d'abord `python main.py`."
        )
        st.stop()
    return df


def fmt_pct(df, cols):
    return {c: "{:.4f}" for c in cols if c in df.columns}


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------

def page_home():
    st.title("📧 Feature Selection & PCA Benchmark")
    st.markdown(
        """
        Ce projet de **Data Mining** étudie l'impact de la **sélection de variables**
        et de la **réduction de dimension (PCA)** sur les performances de modèles de
        classification appliqués au dataset **Spambase** (UCI).
        """
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Observations", "4 601")
    c2.metric("Variables", "57")
    c3.metric("Classes", "Spam / Non-spam")
    c4.metric("Modèles", "5 (+ Dummy)")

    st.subheader("Démarche")
    st.markdown(
        """
        1. **Exploration (EDA)** — structure, qualité, corrélations, valeurs aberrantes.
        2. **Baseline** — toutes les variables, validation croisée stratifiée (5 folds).
        3. **Feature Selection** — ANOVA, Information mutuelle, RFE, Importance RF
           avec k ∈ {10, 20, 40}.
        4. **PCA** — 10, 20 et 40 composantes.
        5. **Benchmark final** — meilleure configuration de chaque approche, évaluée sur le test.
        6. **Interprétabilité** — variables retenues et poids des composantes.
        """
    )

    benchmark = read_metric("final_benchmark.csv")
    if benchmark is not None and benchmark["cv_selected_winner"].any():
        w = benchmark[benchmark["cv_selected_winner"]].iloc[0]
        st.subheader("🏆 Configuration retenue (sélection par F1 en CV)")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Modèle", w["model"])
        c2.metric("Approche", w["approach"])
        c3.metric("Dimensions", int(w["dimensions"]),
                  f"-{w['reduction_pct']:.0f}%", delta_color="inverse")
        c4.metric("F1 (test)", f"{w['test_f1']:.4f}")

    st.caption("Source : https://archive.ics.uci.edu/dataset/94/spambase")


def page_eda():
    st.title("🔍 Analyse exploratoire")

    tabs = st.tabs([
        "Distribution des classes",
        "Statistiques descriptives",
        "Corrélations",
        "Valeurs aberrantes",
        "Variabilité",
    ])

    with tabs[0]:
        col, _ = st.columns([2, 1])
        with col:
            show_figure("class_distribution.png", "Distribution de la variable cible")

    with tabs[1]:
        stats = require(
            read_metric("descriptive_statistics.csv", index_col=0),
            "descriptive_statistics.csv",
        )
        st.dataframe(stats.style.format("{:.3f}"), width="stretch")

    with tabs[2]:
        corr = read_metric("correlation_matrix.csv", index_col=0)
        high = read_metric("high_correlations.csv")

        threshold = st.slider("Seuil de corrélation absolue", 0.5, 1.0, 0.8, 0.05)

        if corr is not None:
            long = (
                corr.stack()
                .rename_axis(["feature_1", "feature_2"])
                .reset_index(name="correlation")
            )
            heat = (
                alt.Chart(long)
                .mark_rect()
                .encode(
                    x=alt.X("feature_1:N", sort=None, title=None,
                            axis=alt.Axis(labels=False, ticks=False)),
                    y=alt.Y("feature_2:N", sort=None, title=None,
                            axis=alt.Axis(labels=False, ticks=False)),
                    color=alt.Color("correlation:Q",
                                    scale=alt.Scale(scheme="redblue",
                                                    domain=[-1, 1], reverse=True)),
                    tooltip=["feature_1", "feature_2",
                             alt.Tooltip("correlation:Q", format=".3f")],
                )
                .properties(height=600)
            )
            st.altair_chart(heat, width="stretch")

            mask = corr.abs().where(
                ~pd.DataFrame(
                    [[i >= j for j in range(len(corr))] for i in range(len(corr))],
                    index=corr.index, columns=corr.columns,
                )
            )
            pairs = (
                mask.stack()
                .rename_axis(["feature_1", "feature_2"])
                .reset_index(name="absolute_correlation")
            )
            pairs = pairs[pairs["absolute_correlation"] >= threshold]
            pairs["correlation"] = [
                corr.loc[a, b] for a, b in zip(pairs["feature_1"], pairs["feature_2"])
            ]
            pairs = pairs.sort_values("absolute_correlation", ascending=False)
            st.markdown(f"**{len(pairs)} paire(s)** avec |r| ≥ {threshold:.2f}")
            st.dataframe(pairs, width="stretch", hide_index=True)
        elif high is not None:
            st.dataframe(high, width="stretch", hide_index=True)

    with tabs[3]:
        out = require(read_metric("outliers.csv", index_col=0), "outliers.csv")
        out = out.rename_axis("feature").reset_index()
        top = st.slider("Nombre de variables affichées", 5, len(out), 20)
        chart = (
            alt.Chart(out.head(top))
            .mark_bar()
            .encode(
                x=alt.X("outlier_percentage:Q", title="% de valeurs aberrantes (IQR)"),
                y=alt.Y("feature:N", sort="-x", title=None),
                tooltip=["feature", "outlier_count",
                         alt.Tooltip("outlier_percentage:Q", format=".2f")],
            )
        )
        st.altair_chart(chart, width="stretch")

    with tabs[4]:
        var = require(
            read_metric("feature_variability.csv", index_col=0),
            "feature_variability.csv",
        )
        var = var.rename_axis("feature").reset_index()
        sparse = var[var["zero_percentage"] >= 95]
        c1, c2 = st.columns(2)
        c1.metric("Variables constantes", int((var["unique_values"] == 1).sum()))
        c2.metric("Variables ≥ 95 % de zéros", len(sparse))
        st.dataframe(var, width="stretch", hide_index=True)


def page_baseline():
    st.title("📏 Baseline — toutes les variables")
    st.caption("Validation croisée stratifiée 5 folds sur l'ensemble d'entraînement.")

    base = require(read_metric("baseline_results.csv"), "baseline_results.csv")

    metric = st.selectbox(
        "Métrique", list(METRIC_LABELS), index=3,
        format_func=METRIC_LABELS.get,
    )

    chart = (
        alt.Chart(base)
        .mark_bar()
        .encode(
            x=alt.X(f"{metric}:Q", title=METRIC_LABELS[metric],
                    scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("model:N", sort="-x", title=None),
            color=alt.Color("model:N", legend=None),
            tooltip=["model", alt.Tooltip(f"{metric}:Q", format=".4f")],
        )
    )
    text = chart.mark_text(align="left", dx=3).encode(
        text=alt.Text(f"{metric}:Q", format=".4f"), color=alt.value("black")
    )
    st.altair_chart(chart + text, width="stretch")

    cols = ["accuracy", "precision", "recall", "f1", "f1_std", "roc_auc",
            "fit_time", "score_time"]
    st.dataframe(
        base.style.format(fmt_pct(base, cols)),
        width="stretch", hide_index=True,
    )


def page_feature_selection():
    st.title("🎯 Feature Selection")

    fs = require(
        read_metric("feature_selection_results.csv"),
        "feature_selection_results.csv",
    )
    best = read_metric("best_feature_selection.csv")

    fs["method_label"] = fs["selection_method"].map(METHOD_LABELS)

    c1, c2 = st.columns(2)
    models = sorted(fs["model"].unique())
    model = c1.selectbox("Modèle", models,
                         index=models.index("XGBoost") if "XGBoost" in models else 0)
    metric = c2.selectbox("Métrique", list(METRIC_LABELS), index=3,
                          format_func=METRIC_LABELS.get)

    sub = fs[fs["model"] == model]

    base = read_metric("baseline_results.csv")
    baseline_value = None
    if base is not None:
        row = base[base["model"] == model]
        if not row.empty:
            baseline_value = float(row[metric].iloc[0])

    line = (
        alt.Chart(sub)
        .mark_line(point=True)
        .encode(
            x=alt.X("n_features:O", title="Nombre de variables (k)"),
            y=alt.Y(f"{metric}:Q", title=METRIC_LABELS[metric],
                    scale=alt.Scale(zero=False)),
            color=alt.Color("method_label:N", title="Méthode"),
            tooltip=["method_label", "n_features",
                     alt.Tooltip(f"{metric}:Q", format=".4f")],
        )
        .properties(height=380)
    )
    layers = [line]
    if baseline_value is not None:
        layers.append(
            alt.Chart(pd.DataFrame({"y": [baseline_value]}))
            .mark_rule(strokeDash=[6, 4], color="gray")
            .encode(y="y:Q", tooltip=[alt.Tooltip("y:Q", title="Baseline",
                                                  format=".4f")])
        )
    st.altair_chart(alt.layer(*layers), width="stretch")
    st.caption("Ligne pointillée : baseline (57 variables).")

    st.subheader("Carte de chaleur — F1 par méthode et k")
    pivot = sub.pivot_table(index="method_label", columns="n_features",
                            values="f1")
    st.dataframe(
        pivot.style.format("{:.4f}").background_gradient(cmap="Greens", axis=None),
        width="stretch",
    )

    if best is not None:
        st.subheader("Meilleure configuration par modèle")
        best = best.copy()
        best["selection_method"] = best["selection_method"].map(METHOD_LABELS)
        cols = ["model", "selection_method", "n_features",
                "baseline_f1", "f1", "f1_difference_pp"]
        st.dataframe(
            best[cols].style.format({
                "baseline_f1": "{:.4f}", "f1": "{:.4f}",
                "f1_difference_pp": "{:+.2f} pp",
            }),
            width="stretch", hide_index=True,
        )

    with st.expander("Tous les résultats"):
        st.dataframe(fs.drop(columns="method_label"),
                     width="stretch", hide_index=True)


def page_pca():
    st.title("🧬 Analyse en Composantes Principales")

    var = require(read_metric("pca_explained_variance.csv"),
                  "pca_explained_variance.csv")

    k = st.slider("Nombre de composantes", 1, len(var), 20)
    cum = float(var.loc[k - 1, "cumulative_variance"])

    c1, c2, c3 = st.columns(3)
    c1.metric("Variance expliquée cumulée", f"{cum:.2%}")
    c2.metric("Réduction de dimension", f"{(1 - k / len(var)):.0%}")
    for threshold in (0.90,):
        n = int((var["cumulative_variance"] < threshold).sum() + 1)
        c3.metric(f"Composantes pour {threshold:.0%}", n)

    var_plot = var.assign(
        cumulative_pct=var["cumulative_variance"] * 100,
        individual_pct=var["explained_variance"] * 100,
    )
    bars = (
        alt.Chart(var_plot)
        .mark_bar(opacity=0.5)
        .encode(
            x=alt.X("component:Q", title="Composante"),
            y=alt.Y("individual_pct:Q", title="Variance expliquée (%)"),
            tooltip=["component", alt.Tooltip("individual_pct:Q", format=".2f")],
        )
    )
    line = (
        alt.Chart(var_plot)
        .mark_line(point=alt.OverlayMarkDef(size=20), color="#d62728")
        .encode(
            x="component:Q",
            y=alt.Y("cumulative_pct:Q", title="Variance cumulée (%)",
                    scale=alt.Scale(domain=[0, 100])),
            tooltip=["component", alt.Tooltip("cumulative_pct:Q", format=".2f")],
        )
    )
    rule = alt.Chart(pd.DataFrame({"x": [k]})).mark_rule(
        strokeDash=[4, 4]).encode(x="x:Q")
    st.altair_chart(
        alt.layer(bars, line + rule).resolve_scale(y="independent")
        .properties(height=380),
        width="stretch",
    )

    pca = read_metric("pca_results.csv")
    if pca is not None:
        st.subheader("Performances (validation croisée)")
        metric = st.selectbox("Métrique", list(METRIC_LABELS), index=3,
                              format_func=METRIC_LABELS.get, key="pca_metric")
        chart = (
            alt.Chart(pca)
            .mark_line(point=True)
            .encode(
                x=alt.X("n_components:O", title="Composantes"),
                y=alt.Y(f"{metric}:Q", title=METRIC_LABELS[metric],
                        scale=alt.Scale(zero=False)),
                color=alt.Color("model:N", title="Modèle"),
                tooltip=["model", "n_components",
                         alt.Tooltip(f"{metric}:Q", format=".4f"),
                         alt.Tooltip("explained_variance:Q", format=".2%")],
            )
            .properties(height=350)
        )
        st.altair_chart(chart, width="stretch")

    best = read_metric("best_pca_results.csv")
    if best is not None:
        st.subheader("Meilleure configuration par modèle")
        cols = ["model", "n_components", "explained_variance",
                "baseline_f1", "f1", "f1_difference_pp"]
        st.dataframe(
            best[cols].style.format({
                "explained_variance": "{:.2%}", "baseline_f1": "{:.4f}",
                "f1": "{:.4f}", "f1_difference_pp": "{:+.2f} pp",
            }),
            width="stretch", hide_index=True,
        )


def page_benchmark():
    st.title("🏆 Benchmark final (ensemble de test)")

    res = require(read_metric("final_benchmark.csv"), "final_benchmark.csv")

    winner = res[res["cv_selected_winner"]]
    if not winner.empty:
        w = winner.iloc[0]
        st.success(
            f"**Configuration sélectionnée par validation croisée :** "
            f"{w['model']} — {w['approach']} ({w['method']}, "
            f"{int(w['dimensions'])} dimensions)"
        )
        c = st.columns(5)
        c[0].metric("Accuracy", f"{w['test_accuracy']:.4f}")
        c[1].metric("Précision", f"{w['test_precision']:.4f}")
        c[2].metric("Rappel", f"{w['test_recall']:.4f}")
        c[3].metric("F1", f"{w['test_f1']:.4f}")
        c[4].metric("ROC-AUC", f"{w['test_roc_auc']:.4f}")

    metrics = {
        "test_f1": "F1-Score",
        "test_accuracy": "Accuracy",
        "test_precision": "Précision",
        "test_recall": "Rappel",
        "test_roc_auc": "ROC-AUC",
        "dimensions": "Nombre de dimensions",
        "fit_time": "Temps d'entraînement (s)",
        "predict_time": "Temps de prédiction (s)",
    }
    metric = st.selectbox("Métrique comparée", list(metrics),
                          format_func=metrics.get)

    y_scale = (alt.Scale(domain=[0.8, 1]) if metric.startswith("test_")
               else alt.Scale())
    chart = (
        alt.Chart(res)
        .mark_bar()
        .encode(
            x=alt.X("model:N", title=None, axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset("approach:N", sort=APPROACH_ORDER),
            y=alt.Y(f"{metric}:Q", title=metrics[metric], scale=y_scale),
            color=alt.Color("approach:N", sort=APPROACH_ORDER, title="Approche"),
            tooltip=["model", "approach", "method", "dimensions",
                     alt.Tooltip(f"{metric}:Q", format=".4f")],
        )
        .properties(height=420)
    )
    st.altair_chart(chart, width="stretch")

    st.subheader("Matrice de confusion")
    c1, c2 = st.columns(2)
    model = c1.selectbox("Modèle", sorted(res["model"].unique()), key="cm_model")
    approach = c2.selectbox("Approche", APPROACH_ORDER, key="cm_approach")
    row = res[(res["model"] == model) & (res["approach"] == approach)]
    if not row.empty:
        r = row.iloc[0]
        cm = pd.DataFrame(
            [[int(r["TN"]), int(r["FP"])], [int(r["FN"]), int(r["TP"])]],
            index=["Réel : Non-spam", "Réel : Spam"],
            columns=["Prédit : Non-spam", "Prédit : Spam"],
        )
        col, _ = st.columns([1, 1])
        col.dataframe(cm.style.background_gradient(cmap="Blues", axis=None),
                      width="stretch")

    st.subheader("Tableau complet")
    num_cols = [c for c in res.columns if c.startswith(("cv_f1", "test_"))]
    st.dataframe(
        res.style.format({**{c: "{:.4f}" for c in num_cols},
                          "reduction_pct": "{:.1f} %",
                          "fit_time": "{:.3f}", "predict_time": "{:.4f}"}),
        width="stretch", hide_index=True,
    )

    with st.expander("Figures générées par main.py"):
        for name in ["test_f1", "test_accuracy", "test_roc_auc",
                     "dimensions", "fit_time", "predict_time"]:
            show_figure(f"benchmark_{name}.png")


def page_interpretability():
    st.title("💡 Interprétabilité")

    feats = read_metric("selected_features.csv")
    weights = read_metric("pca_component_weights.csv")

    tab1, tab2 = st.tabs(["Variables sélectionnées", "Composantes PCA"])

    with tab1:
        feats = require(feats, "selected_features.csv")
        model = st.selectbox("Modèle", sorted(feats["model"].unique()),
                             key="fs_model")
        sel = feats[feats["model"] == model]
        method = sel["method"].iloc[0] if not sel.empty else "—"

        all_features = (
            weights["feature"].unique().tolist() if weights is not None else []
        )
        removed = [f for f in all_features if f not in set(sel["feature"])]

        c1, c2, c3 = st.columns(3)
        c1.metric("Méthode", METHOD_LABELS.get(method, method))
        c2.metric("Variables retenues", len(sel))
        c3.metric("Variables écartées", len(removed))

        def family(f):
            if f.startswith("word_freq_"):
                return "Mots"
            if f.startswith("char_freq_"):
                return "Caractères"
            return "Majuscules"

        fam = pd.DataFrame({
            "feature": all_features,
            "statut": ["Retenue" if f in set(sel["feature"]) else "Écartée"
                       for f in all_features],
        })
        fam["famille"] = fam["feature"].map(family)
        chart = (
            alt.Chart(fam)
            .mark_bar()
            .encode(
                x=alt.X("count():Q", title="Nombre de variables"),
                y=alt.Y("famille:N", title=None),
                color=alt.Color("statut:N",
                                scale=alt.Scale(domain=["Retenue", "Écartée"],
                                                range=["#2ca02c", "#bbbbbb"])),
            )
            .properties(height=160)
        )
        st.altair_chart(chart, width="stretch")

        c1, c2 = st.columns(2)
        c1.markdown("**Variables retenues**")
        c1.dataframe(sel[["feature"]], width="stretch", hide_index=True)
        c2.markdown("**Variables écartées**")
        c2.dataframe(pd.DataFrame({"feature": removed}),
                     width="stretch", hide_index=True)

    with tab2:
        weights = require(weights, "pca_component_weights.csv")
        c1, c2, c3 = st.columns(3)
        model = c1.selectbox("Modèle", sorted(weights["model"].unique()),
                             key="pca_model")
        w = weights[weights["model"] == model]
        comps = sorted(w["component"].unique(), key=lambda c: int(c[2:]))
        comp = c2.selectbox("Composante", comps)
        top = c3.slider("Top variables", 3, 30, 10)

        data = (
            w[w["component"] == comp]
            .nlargest(top, "absolute_weight")
        )
        chart = (
            alt.Chart(data)
            .mark_bar()
            .encode(
                x=alt.X("weight:Q", title="Poids (loading)"),
                y=alt.Y("feature:N", sort=alt.EncodingSortField(
                    "absolute_weight", order="descending"), title=None),
                color=alt.condition("datum.weight > 0",
                                    alt.value("#1f77b4"), alt.value("#d62728")),
                tooltip=["feature", alt.Tooltip("weight:Q", format=".4f")],
            )
            .properties(height=max(200, 25 * top))
        )
        st.altair_chart(chart, width="stretch")
        st.caption("Bleu : contribution positive — Rouge : contribution négative.")


def page_experiment():
    st.title("🧪 Expérimentation interactive")
    st.markdown(
        "Entraînez une configuration au choix avec les pipelines du projet "
        "(`src/models.py`, `src/feature_selection.py`, `src/pca.py`) et évaluez-la "
        "sur l'ensemble de test. **Aucun fichier de résultats n'est modifié.**"
    )

    with st.form("experiment"):
        c1, c2, c3 = st.columns(3)
        approach = c1.radio("Approche", APPROACH_ORDER)
        model_names = [m for m in get_models() if m != "Dummy Classifier"]
        model = c2.selectbox("Modèle", model_names,
                             index=model_names.index("XGBoost"))
        method = c3.selectbox(
            "Méthode de sélection (Feature Selection)",
            list(METHOD_LABELS), format_func=METHOD_LABELS.get,
        )
        k = st.slider("Nombre de variables / composantes (k)", 1, 57, 20)
        submitted = st.form_submit_button("Lancer l'entraînement", type="primary")

    if not submitted:
        return

    try:
        X_train, X_test, y_train, y_test = get_split()
    except Exception as exc:  # réseau indisponible, etc.
        st.error(f"Impossible de charger le dataset : {exc}")
        return

    if approach == "Baseline":
        pipeline = get_models()[model]
        dims = X_train.shape[1]
    elif approach == "Feature Selection":
        pipeline = get_feature_selection_models(method, k)[model]
        dims = k
    else:
        pipeline = get_pca_models(k)[model]
        dims = k

    with st.spinner("Entraînement en cours…"):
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

    st.subheader(f"Résultats — {model} | {approach} | {dims} dimensions")
    c = st.columns(5)
    c[0].metric("Accuracy", f"{accuracy_score(y_test, y_pred):.4f}")
    c[1].metric("Précision", f"{precision_score(y_test, y_pred, zero_division=0):.4f}")
    c[2].metric("Rappel", f"{recall_score(y_test, y_pred, zero_division=0):.4f}")
    c[3].metric("F1", f"{f1_score(y_test, y_pred, zero_division=0):.4f}")
    c[4].metric("ROC-AUC", f"{roc_auc_score(y_test, y_score):.4f}")

    c1, c2 = st.columns(2)
    c1.metric("Temps d'entraînement", f"{fit_time:.3f} s")
    c2.metric("Temps de prédiction", f"{predict_time:.4f} s")

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
    cm = pd.DataFrame(
        [[tn, fp], [fn, tp]],
        index=["Réel : Non-spam", "Réel : Spam"],
        columns=["Prédit : Non-spam", "Prédit : Spam"],
    )
    c1, c2 = st.columns(2)
    c1.markdown("**Matrice de confusion**")
    c1.dataframe(cm.style.background_gradient(cmap="Blues", axis=None),
                 width="stretch")

    if approach == "Feature Selection":
        selector = pipeline.named_steps["selector"]
        selected = X_train.columns[selector.get_support()]
        c2.markdown(f"**{len(selected)} variables retenues**")
        c2.dataframe(pd.DataFrame({"feature": selected}),
                     width="stretch", hide_index=True, height=300)
    elif approach == "PCA":
        pca = pipeline.named_steps["pca"]
        c2.metric("Variance expliquée",
                  f"{pca.explained_variance_ratio_.sum():.2%}")


# ---------------------------------------------------------------------------
# Navigation
# ---------------------------------------------------------------------------

PAGES = {
    "🏠 Accueil": page_home,
    "🔍 Exploration (EDA)": page_eda,
    "📏 Baseline": page_baseline,
    "🎯 Feature Selection": page_feature_selection,
    "🧬 PCA": page_pca,
    "🏆 Benchmark final": page_benchmark,
    "💡 Interprétabilité": page_interpretability,
    "🧪 Expérimentation": page_experiment,
}

with st.sidebar:
    st.header("Navigation")
    choice = st.radio("Page", list(PAGES), label_visibility="collapsed")
    st.divider()
    st.caption(
        "Les pages d'analyse lisent les résultats de `results/` produits par "
        "`python main.py`."
    )

PAGES[choice]()
