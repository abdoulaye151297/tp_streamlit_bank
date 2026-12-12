"""
TP Streamlit et Machine Learning - Bank Marketing
Lancement :  streamlit run app.py
"""
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from bank_ml import (CAT_FEATURES, EDUCATION_FR, FEATURES, JOB_FR, MARITAL_FR,
                     NUM_FEATURES, YESNO_FR, BankDataset, BankModel,
                     DataVisualizer)

DATA_PATH = Path(__file__).parent / "data" / "bank-full.csv"

st.set_page_config(page_title="Bank Marketing - Machine Learning",
                   page_icon="🏦", layout="wide")


# --------------------------------------------------------------------------
# Données (mises en cache) et état de session
# --------------------------------------------------------------------------
@st.cache_data(show_spinner="Chargement des données…")
def load_data(source) -> pd.DataFrame:
    return BankDataset(source).load()


@st.cache_data
def split_data(df: pd.DataFrame):
    ds = BankDataset(None)
    ds._df = df
    return ds.prepare(test_size=0.2, random_state=42)


if "models" not in st.session_state:
    st.session_state["models"] = {}        # nom -> BankModel entraîné
if "uploaded" not in st.session_state:
    st.session_state["uploaded"] = None


def get_df() -> pd.DataFrame:
    up = st.session_state["uploaded"]
    return load_data(up) if up is not None else load_data(str(DATA_PATH))


df = get_df()
X_train, X_test, y_train, y_test = split_data(df)


# --------------------------------------------------------------------------
# Menu latéral
# --------------------------------------------------------------------------
st.sidebar.title("🏦 Bank Marketing")
page = st.sidebar.radio(
    "Navigation",
    ["🏠 Accueil", "🗂️ Données", "📊 Visualisation",
     "🧠 Apprentissage", "📈 Évaluation", "🎯 Prédiction"],
)
st.sidebar.markdown("---")
n_models = len(st.session_state["models"])
st.sidebar.caption(f"Modèles entraînés : **{n_models}/3**")


# ==========================================================================
# ACCUEIL
# ==========================================================================
if page == "🏠 Accueil":
    st.title("Bank Marketing - Machine Learning")
    st.markdown("##### Machine Learning Dashboard")
    st.markdown("---")
    st.header("Bienvenue dans l'application")
    st.write("Application d'analyse et de prédiction des souscriptions bancaires "
             "à un dépôt à terme, à partir du jeu de données *Bank Marketing* "
             "(UCI Machine Learning Repository).")

    c1, c2, c3 = st.columns(3)
    c1.metric("Clients", f"{df.shape[0]:,}".replace(",", " "))
    c2.metric("Variables retenues", len(FEATURES) + 1)
    c3.metric("Taux de souscription", f"{(df['y'] == 'yes').mean():.1%}")

    st.markdown("""
**Parcours de l'application**

1. **Données** : chargement, aperçu, statistiques, valeurs manquantes, filtre sur l'âge.
2. **Visualisation** : quatre graphiques interactifs (Plotly).
3. **Apprentissage** : choix d'un modèle, réglage d'un hyperparamètre, entraînement.
4. **Évaluation** : métriques, matrice de confusion et comparaison des modèles.
5. **Prédiction** : formulaire pour estimer la souscription d'un nouveau client.
""")


# ==========================================================================
# DONNÉES
# ==========================================================================
elif page == "🗂️ Données":
    st.title("🗂️ Chargement et exploration des données")

    up = st.file_uploader("Charger un autre fichier bank-full.csv (séparateur ;)",
                          type="csv")
    if up is not None:
        st.session_state["uploaded"] = up
        st.session_state["models"] = {}
        st.rerun()
    if st.session_state["uploaded"] is not None and st.button("Revenir au fichier par défaut"):
        st.session_state["uploaded"] = None
        st.session_state["models"] = {}
        st.rerun()

    info = BankDataset(None)
    info._df = df
    desc = info.describe()

    c1, c2, c3 = st.columns(3)
    c1.metric("Lignes (clients)", f"{desc['n_rows']:,}".replace(",", " "))
    c2.metric("Colonnes", desc["n_cols"])
    c3.metric("Clients ayant souscrit", f"{desc['subscription_rate']:.2%}")

    st.subheader("Dix premières observations")
    st.dataframe(df.head(10), use_container_width=True)

    st.subheader("Types de variables")
    c1, c2 = st.columns(2)
    c1.markdown("**Numériques** : " + ", ".join(f"`{c}`" for c in desc["numeric"]))
    c2.markdown("**Catégorielles** : " + ", ".join(f"`{c}`" for c in desc["categorical"]))

    st.subheader("Statistiques descriptives")
    st.dataframe(desc["stats"].round(2), use_container_width=True)

    st.subheader("Valeurs manquantes")
    missing = desc["missing"].rename("valeurs manquantes").to_frame().T
    st.dataframe(missing, use_container_width=True)
    if desc["missing"].sum() == 0:
        st.success("Aucune valeur manquante dans le jeu de données. "
                   "(Remarque : certaines modalités valent « unknown », "
                   "elles sont conservées comme une catégorie à part entière.)")

    st.subheader("Filtre sur l'âge des clients")
    a_min, a_max = int(df["age"].min()), int(df["age"].max())
    age_range = st.slider("Tranche d'âge", a_min, a_max, (25, 60))
    filtered = info.filter_age(*age_range)
    c1, c2 = st.columns(2)
    c1.metric("Clients dans la tranche", f"{len(filtered):,}".replace(",", " "))
    c2.metric("Taux de souscription dans la tranche",
              f"{(filtered['y'] == 'yes').mean():.2%}" if len(filtered) else "-")
    st.dataframe(filtered, use_container_width=True, height=300)


# ==========================================================================
# VISUALISATION
# ==========================================================================
elif page == "📊 Visualisation":
    st.title("📊 Visualisation des données")
    viz = DataVisualizer(df)

    c1, c2 = st.columns(2)
    c1.plotly_chart(viz.pie(), use_container_width=True)
    c2.plotly_chart(viz.histogram(), use_container_width=True)
    c1, c2 = st.columns(2)
    c1.plotly_chart(viz.bar(), use_container_width=True)
    hide = c2.checkbox("Masquer les valeurs extrêmes du solde", value=True)
    c2.plotly_chart(viz.boxplot(hide_outliers=hide), use_container_width=True)

    st.subheader("Solde bancaire selon la souscription")
    st.dataframe(df.groupby("y")["balance"].describe().rename(index=YESNO_FR).round(0),
                 use_container_width=True)


# ==========================================================================
# APPRENTISSAGE
# ==========================================================================
elif page == "🧠 Apprentissage":
    st.title("🧠 Apprentissage automatique")

    with st.expander("Prétraitement appliqué", expanded=False):
        st.markdown(f"""
- Variables explicatives (7) : {", ".join(f"`{f}`" for f in FEATURES)}
- Cible `y` transformée en 0 (*no*) / 1 (*yes*)
- `StandardScaler` sur {", ".join(f"`{f}`" for f in NUM_FEATURES)}
- `OneHotEncoder(handle_unknown="ignore")` sur {", ".join(f"`{f}`" for f in CAT_FEATURES)}
- Séparation `train_test_split(test_size=0.2, random_state=42, stratify=y)` :
  **{len(X_train)}** lignes d'entraînement / **{len(X_test)}** lignes de test
- Le prétraitement est intégré dans un `Pipeline` : il est ajusté **uniquement** sur l'entraînement.
""")

    st.subheader("Configuration de l'apprentissage")
    algo = st.selectbox("Algorithme", list(BankModel.ALGORITHMS))

    if algo == "Régression logistique":
        hp = st.select_slider("Paramètre de régularisation C",
                              options=[0.001, 0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 100.0],
                              value=1.0)
    elif algo == "Arbre de décision":
        hp = st.slider("Profondeur maximale (max_depth)", 1, 30, 5)
    else:
        hp = st.slider("Nombre d'arbres (n_estimators)", 10, 300, 100, step=10)

    balanced = st.checkbox(
        "Pondérer les classes (class_weight='balanced')", value=False,
        help="Les souscripteurs ne représentent que ~12 % des clients. "
             "La pondération pénalise davantage les erreurs sur la classe minoritaire "
             "et améliore le rappel.")

    c1, c2 = st.columns(2)
    if c1.button("Valider la configuration et entraîner", type="primary"):
        with st.spinner(f"Entraînement : {algo}…"):
            model = BankModel(algo, hp, balanced=balanced).train(X_train, y_train)
            model.evaluate(X_test, y_test)
            st.session_state["models"][algo] = model
        st.success(f"Modèle « {algo} » entraîné (hyperparamètre = {hp}). "
                   f"F1-score test : {model.metrics['F1-score']:.3f}")

    if c2.button("Entraîner les trois modèles (valeurs par défaut)"):
        defaults = {"Régression logistique": 1.0, "Arbre de décision": 5,
                    "Forêt aléatoire": 100}
        with st.spinner("Entraînement des trois modèles…"):
            for name, value in defaults.items():
                m = BankModel(name, value, balanced=balanced).train(X_train, y_train)
                m.evaluate(X_test, y_test)
                st.session_state["models"][name] = m
        st.success("Les trois modèles sont entraînés.")

    if st.session_state["models"]:
        st.subheader("Modèles disponibles en mémoire")
        st.dataframe(pd.DataFrame([
            {"Modèle": n, "Hyperparamètre": m.hyperparam,
             "Classes pondérées": "Oui" if m.balanced else "Non"}
            for n, m in st.session_state["models"].items()
        ]), use_container_width=True, hide_index=True)


# ==========================================================================
# ÉVALUATION
# ==========================================================================
elif page == "📈 Évaluation":
    st.title("📈 Évaluation des modèles")
    models = st.session_state["models"]
    if not models:
        st.warning("Aucun modèle entraîné : rendez-vous d'abord sur la page Apprentissage.")
        st.stop()

    # Prédictions sur le test et métriques (déjà calculées à l'entraînement, recalculées ici)
    rows = []
    for name, m in models.items():
        m.evaluate(X_test, y_test)
        rows.append({"Modèle": m.label, **m.metrics})
    results = pd.DataFrame(rows)

    st.subheader("Tableau des performances (jeu de test)")
    st.dataframe(results.style.format({k: "{:.3f}" for k in
                                       ["Accuracy", "Precision", "Recall", "F1-score"]})
                 .highlight_max(subset=["Accuracy", "Precision", "Recall", "F1-score"],
                                color="#d4edda"),
                 use_container_width=True, hide_index=True)

    st.subheader("Matrice de confusion")
    choice = st.selectbox("Modèle", list(models))
    cm = models[choice].confusion
    fig = px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                    x=["Non", "Oui"], y=["Non", "Oui"],
                    labels={"x": "Classe prédite", "y": "Classe réelle", "color": "Effectif"})
    fig.update_layout(width=480, height=420)
    c1, c2 = st.columns([1, 1])
    c1.plotly_chart(fig)
    tn, fp, fn, tp = cm.ravel()
    c2.markdown(f"""
- **Vrais négatifs** : {tn}
- **Faux positifs** : {fp}
- **Faux négatifs** : {fn}
- **Vrais positifs** : {tp}
""")

    st.subheader("Comparaison graphique")
    long = results.melt(id_vars="Modèle", var_name="Métrique", value_name="Score")
    fig = px.bar(long, x="Modèle", y="Score", color="Métrique", barmode="group",
                 text=long["Score"].map(lambda v: f"{v:.2f}"), range_y=[0, 1])
    st.plotly_chart(fig, use_container_width=True)

    best_acc = results.loc[results["Accuracy"].idxmax(), "Modèle"]
    best_f1 = results.loc[results["F1-score"].idxmax(), "Modèle"]
    st.info(f"Meilleure Accuracy : **{best_acc}** — Meilleur F1-score : **{best_f1}**")

    with st.expander("Validation croisée (5 plis, F1-score)"):
        if st.button("Lancer la validation croisée"):
            X_all = pd.concat([X_train, X_test]); y_all = pd.concat([y_train, y_test])
            cv_rows = []
            with st.spinner("Validation croisée en cours…"):
                for name, m in models.items():
                    s = m.cross_validate(X_all, y_all, cv=5, scoring="f1")
                    cv_rows.append({"Modèle": m.label, "F1 moyen": s.mean(), "Écart-type": s.std()})
            st.dataframe(pd.DataFrame(cv_rows).round(3), hide_index=True)


# ==========================================================================
# PRÉDICTION
# ==========================================================================
else:
    st.title("🎯 Prédiction bancaire")
    models = st.session_state["models"]
    if not models:
        st.warning("Aucun modèle entraîné : rendez-vous d'abord sur la page Apprentissage.")
        st.stop()

    model_name = st.selectbox("Modèle utilisé", list(models))
    model = models[model_name]

    def options(col, mapping):
        return sorted(df[col].unique(), key=lambda v: mapping.get(v, v))

    with st.form("prediction"):
        c1, c2 = st.columns(2)
        age = c1.number_input("Âge", min_value=18, max_value=100, value=35)
        job = c2.selectbox("Profession", options("job", JOB_FR),
                           index=options("job", JOB_FR).index("technician"),
                           format_func=lambda v: JOB_FR.get(v, v))
        marital = c1.selectbox("Situation matrimoniale", options("marital", MARITAL_FR),
                               index=options("marital", MARITAL_FR).index("married"),
                               format_func=lambda v: MARITAL_FR.get(v, v))
        education = c2.selectbox("Niveau d'études", options("education", EDUCATION_FR),
                                 index=options("education", EDUCATION_FR).index("tertiary"),
                                 format_func=lambda v: EDUCATION_FR.get(v, v))
        balance = c1.number_input("Solde bancaire (€)", value=2500, step=100)
        housing = c2.selectbox("Crédit immobilier", ["no", "yes"],
                               format_func=lambda v: YESNO_FR[v])
        loan = c1.selectbox("Prêt personnel", ["no", "yes"],
                            format_func=lambda v: YESNO_FR[v])
        submitted = st.form_submit_button("Prédire la souscription", type="primary",
                                          use_container_width=True)

    if submitted:
        client = pd.DataFrame([{
            "age": age, "job": job, "marital": marital, "education": education,
            "balance": balance, "housing": housing, "loan": loan,
        }])[FEATURES]
        pred = int(model.predict(client)[0])
        proba = float(model.predict_proba(client)[0])
        if pred == 1:
            st.markdown("### :green[Souscription : Oui]")
        else:
            st.markdown("### :red[Souscription : Non]")
        st.metric("Probabilité estimée de souscription", f"{proba:.0%}")
        st.progress(proba)
        st.caption(f"Modèle : {model_name} (seuil de décision 0,5)")
