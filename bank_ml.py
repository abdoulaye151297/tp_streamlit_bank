"""
bank_ml.py - Classes métier du TP Bank Marketing (exercice bonus POO).

    BankDataset    : chargement, description et préparation des données
    DataVisualizer : graphiques Plotly (pie, histogramme, barres, boxplot)
    BankModel      : pipeline prétraitement + classifieur (train / predict / evaluate)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import (StratifiedKFold, cross_val_score,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

# --------------------------------------------------------------------------
# Constantes
# --------------------------------------------------------------------------
NUM_FEATURES = ["age", "balance"]
CAT_FEATURES = ["job", "marital", "education", "housing", "loan"]
FEATURES = ["age", "job", "marital", "education", "balance", "housing", "loan"]
TARGET = "y"

# Traductions pour l'affichage (les valeurs d'origine restent utilisées par le modèle)
JOB_FR = {
    "admin.": "Employé administratif", "blue-collar": "Ouvrier",
    "entrepreneur": "Entrepreneur", "housemaid": "Employé de maison",
    "management": "Cadre", "retired": "Retraité",
    "self-employed": "Indépendant", "services": "Services",
    "student": "Étudiant", "technician": "Technicien",
    "unemployed": "Sans emploi", "unknown": "Inconnu",
}
MARITAL_FR = {"married": "Marié(e)", "single": "Célibataire", "divorced": "Divorcé(e)"}
EDUCATION_FR = {"primary": "Primaire", "secondary": "Secondaire",
                "tertiary": "Supérieur", "unknown": "Inconnu"}
YESNO_FR = {"yes": "Oui", "no": "Non"}

COLOR_NO = "#4C78A8"   # bleu
COLOR_YES = "#54A24B"  # vert


# --------------------------------------------------------------------------
# BankDataset
# --------------------------------------------------------------------------
class BankDataset:
    """Encapsule le jeu de données Bank Marketing."""

    def __init__(self, source, sep: str = ";"):
        self._source = source
        self._sep = sep
        self._df: pd.DataFrame | None = None

    # ---- chargement -----------------------------------------------------
    def load(self) -> pd.DataFrame:
        self._df = pd.read_csv(self._source, sep=self._sep)
        return self._df

    @property
    def df(self) -> pd.DataFrame:
        if self._df is None:
            self.load()
        return self._df

    # ---- exploration ----------------------------------------------------
    def describe(self) -> dict:
        df = self.df
        return {
            "n_rows": df.shape[0],
            "n_cols": df.shape[1],
            "numeric": df.select_dtypes(include="number").columns.tolist(),
            "categorical": df.select_dtypes(exclude="number").columns.tolist(),
            "missing": df.isnull().sum(),
            "stats": df.describe(),
            "subscription_rate": (df[TARGET] == "yes").mean(),
        }

    def filter_age(self, age_min: int, age_max: int) -> pd.DataFrame:
        return self.df[(self.df["age"] >= age_min) & (self.df["age"] <= age_max)]

    # ---- préparation ----------------------------------------------------
    def prepare(self, test_size: float = 0.2, random_state: int = 42):
        """Sélection des 7 variables, cible 0/1 et séparation stratifiée."""
        X = self.df[FEATURES].copy()
        y = (self.df[TARGET] == "yes").astype(int)
        return train_test_split(X, y, test_size=test_size,
                                random_state=random_state, stratify=y)


# --------------------------------------------------------------------------
# DataVisualizer
# --------------------------------------------------------------------------
class DataVisualizer:
    """Produit les graphiques Plotly de la page Visualisation."""

    AGE_BINS = [17, 25, 35, 45, 55, 65, 120]
    AGE_LABELS = ["18-25", "26-35", "36-45", "46-55", "56-65", "66+"]

    def __init__(self, df: pd.DataFrame):
        self._df = df.copy()
        self._df["souscription"] = self._df[TARGET].map(YESNO_FR)

    def pie(self):
        counts = self._df["souscription"].value_counts().reset_index()
        counts.columns = ["souscription", "effectif"]
        fig = px.pie(counts, names="souscription", values="effectif", hole=0.5,
                     color="souscription",
                     color_discrete_map={"Non": COLOR_NO, "Oui": COLOR_YES},
                     title="1. Distribution des souscriptions")
        fig.update_traces(textinfo="percent+label")
        return fig

    def histogram(self):
        d = self._df.copy()
        d["tranche_age"] = pd.cut(d["age"], bins=self.AGE_BINS, labels=self.AGE_LABELS)
        fig = px.histogram(d, x="tranche_age",
                           category_orders={"tranche_age": self.AGE_LABELS},
                           color_discrete_sequence=[COLOR_NO],
                           title="2. Distribution de l'âge des clients",
                           labels={"tranche_age": "Tranche d'âge"})
        fig.update_layout(yaxis_title="Nombre de clients", bargap=0.15)
        return fig

    def subscription_rate_by_job(self) -> pd.DataFrame:
        d = self._df.copy()
        d["y_num"] = (d[TARGET] == "yes").astype(int)   # yes/no -> 1/0
        rate = (d.groupby("job")["y_num"].mean()
                .sort_values(ascending=False).reset_index())
        rate.columns = ["job", "taux"]
        rate["profession"] = rate["job"].map(JOB_FR)
        return rate

    def bar(self):
        rate = self.subscription_rate_by_job()
        fig = px.bar(rate, x="profession", y="taux",
                     text=rate["taux"].map(lambda v: f"{v:.1%}"),
                     color_discrete_sequence=[COLOR_NO],
                     title="3. Taux de souscription par profession",
                     labels={"profession": "Profession", "taux": "Taux de souscription"})
        fig.update_layout(yaxis_tickformat=".0%")
        return fig

    def boxplot(self, hide_outliers: bool = True):
        fig = px.box(self._df, x="souscription", y="balance", color="souscription",
                     category_orders={"souscription": ["Non", "Oui"]},
                     color_discrete_map={"Non": COLOR_NO, "Oui": COLOR_YES},
                     points=False if hide_outliers else "outliers",
                     title="4. Distribution du solde bancaire selon la souscription",
                     labels={"souscription": "Souscription", "balance": "Solde (€)"})
        if hide_outliers:
            q1, q3 = self._df["balance"].quantile([0.25, 0.75])
            iqr = q3 - q1
            fig.update_yaxes(range=[q1 - 2 * iqr, q3 + 3 * iqr])
        fig.update_layout(showlegend=False)
        return fig


# --------------------------------------------------------------------------
# BankModel
# --------------------------------------------------------------------------
class BankModel:
    """Pipeline (prétraitement + classifieur) pour un des trois algorithmes."""

    ALGORITHMS = {
        "Régression logistique": ("C", LogisticRegression),
        "Arbre de décision": ("max_depth", DecisionTreeClassifier),
        "Forêt aléatoire": ("n_estimators", RandomForestClassifier),
    }
    SHORT_NAMES = {
        "Régression logistique": "Logistic Regression",
        "Arbre de décision": "Decision Tree",
        "Forêt aléatoire": "Random Forest",
    }

    def __init__(self, algorithm: str, hyperparam, balanced: bool = False,
                 random_state: int = 42):
        if algorithm not in self.ALGORITHMS:
            raise ValueError(f"Algorithme inconnu : {algorithm}")
        self.algorithm = algorithm
        self.hyperparam = hyperparam
        self.balanced = balanced
        self._random_state = random_state
        self._pipeline = self._build_pipeline()
        self.metrics: dict | None = None
        self.confusion: np.ndarray | None = None

    # ---- construction ---------------------------------------------------
    @staticmethod
    def build_preprocessor() -> ColumnTransformer:
        return ColumnTransformer([
            ("num", StandardScaler(), NUM_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES),
        ])

    def _build_classifier(self):
        param_name, cls = self.ALGORITHMS[self.algorithm]
        kwargs = {param_name: self.hyperparam}
        if self.balanced:
            kwargs["class_weight"] = "balanced"
        if cls is LogisticRegression:
            kwargs["max_iter"] = 1000
        else:
            kwargs["random_state"] = self._random_state
        if cls is RandomForestClassifier:
            kwargs["n_jobs"] = -1
        return cls(**kwargs)

    def _build_pipeline(self) -> Pipeline:
        return Pipeline([
            ("preprocess", self.build_preprocessor()),
            ("classifier", self._build_classifier()),
        ])

    @property
    def pipeline(self) -> Pipeline:
        return self._pipeline

    @property
    def label(self) -> str:
        return self.SHORT_NAMES[self.algorithm]

    # ---- cycle de vie ---------------------------------------------------
    def train(self, X_train, y_train):
        self._pipeline.fit(X_train, y_train)   # prétraitement ajusté sur le train uniquement
        return self

    def predict(self, X):
        return self._pipeline.predict(X)

    def predict_proba(self, X):
        return self._pipeline.predict_proba(X)[:, 1]

    def evaluate(self, X_test, y_test) -> dict:
        y_pred = self.predict(X_test)
        self.metrics = {
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred, zero_division=0),
            "Recall": recall_score(y_test, y_pred, zero_division=0),
            "F1-score": f1_score(y_test, y_pred, zero_division=0),
        }
        self.confusion = confusion_matrix(y_test, y_pred)
        return self.metrics

    def cross_validate(self, X, y, cv: int = 5, scoring: str = "f1") -> np.ndarray:
        fresh = BankModel(self.algorithm, self.hyperparam, self.balanced,
                          self._random_state).pipeline
        folds = StratifiedKFold(n_splits=cv, shuffle=True, random_state=self._random_state)
        return cross_val_score(fresh, X, y, cv=folds, scoring=scoring, n_jobs=-1)
