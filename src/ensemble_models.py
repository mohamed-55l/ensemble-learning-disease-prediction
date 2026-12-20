"""
Les 15 variantes d'ensemble de l'article de référence (Mahajan et al., 2024).

Ce fichier est PARTAGÉ par tout le groupe : chacun l'importe dans son notebook,
ce qui garantit que les 16 jeux de données sont traités avec exactement les
mêmes modèles et les mêmes grilles d'hyperparamètres (résultats comparables).

Famille        | Variantes
---------------|---------------------------------------------------------------
Bagging        | Classical Bagging, Decision Tree*, Dagging, Random Forest,
               | Extra Trees, Random Subspace
Boosting       | Classical Boosting, AdaBoost, CatBoost, XGBoost, LightGBM,
               | LogitBoost
Stacking       | Classical Stacking, Two-Level Stacking, Multi-Level Stacking

* L'article range l'arbre de décision dans la famille Bagging ; ici c'est un
  arbre seul, qui sert de point de comparaison (baseline).

L'article ne détaille pas l'implémentation de chaque variante ; nos choix
(documentés ci-dessous) sont donc une interprétation raisonnable.
"""
import warnings

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier,
                              ExtraTreesClassifier, GradientBoostingClassifier,
                              RandomForestClassifier, StackingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from xgboost import XGBClassifier

RANDOM_STATE = 42

# Bibliothèques optionnelles : si elles manquent, le modèle est ignoré
try:
    from lightgbm import LGBMClassifier
except Exception:  # ImportError, ou DLL bloquée sous Windows
    LGBMClassifier = None
try:
    from catboost import CatBoostClassifier
except Exception:
    CatBoostClassifier = None


# ---------------------------------------------------------------------------
# Deux variantes absentes de scikit-learn, implémentées ici
# ---------------------------------------------------------------------------
class DaggingClassifier(ClassifierMixin, BaseEstimator):
    """Dagging (Disjoint aggregating, Ting & Witten 1997).

    Contrairement au Bagging (échantillons bootstrap qui se chevauchent), les
    données sont découpées en `n_estimators` sous-ensembles DISJOINTS et
    stratifiés ; un modèle est entraîné sur chacun, puis on moyenne les
    probabilités. Les modèles voient des données différentes, donc ils sont
    moins corrélés.
    """

    def __init__(self, estimator=None, n_estimators=5,
                 random_state=RANDOM_STATE):
        self.estimator = estimator
        self.n_estimators = n_estimators
        self.random_state = random_state

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        base = self.estimator or DecisionTreeClassifier(
            random_state=self.random_state)
        self.classes_ = np.unique(y)
        skf = StratifiedKFold(self.n_estimators, shuffle=True,
                              random_state=self.random_state)
        # chaque "fold de test" de la CV est un sous-ensemble disjoint
        self.estimators_ = [clone(base).fit(X[idx], y[idx])
                            for _, idx in skf.split(X, y)]
        return self

    def predict_proba(self, X):
        X = np.asarray(X)
        probas = np.zeros((len(X), len(self.classes_)))
        for est in self.estimators_:
            # un sous-ensemble peut manquer une classe rare : on réaligne
            p = est.predict_proba(X)
            for j, c in enumerate(est.classes_):
                probas[:, np.searchsorted(self.classes_, c)] += p[:, j]
        return probas / len(self.estimators_)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class LogitBoostClassifier(ClassifierMixin, BaseEstimator):
    """LogitBoost binaire (Friedman, Hastie & Tibshirani 2000).

    Boosting qui minimise la perte logistique par une méthode de Newton :
    à chaque itération, un arbre de régression peu profond est ajusté sur une
    "réponse de travail" z pondérée par w = p(1-p). Pour le multiclasse, on
    l'enveloppe dans OneVsRestClassifier (voir get_models).
    """

    def __init__(self, n_estimators=100, learning_rate=0.5, max_depth=1,
                 random_state=RANDOM_STATE):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.random_state = random_state

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y)
        self.classes_ = np.unique(y)
        y01 = (y == self.classes_[1]).astype(float)
        F = np.zeros(len(y01))
        self.estimators_ = []
        for _ in range(self.n_estimators):
            p = 1.0 / (1.0 + np.exp(-2.0 * F))
            w = np.clip(p * (1 - p), 1e-10, None)
            z = np.clip((y01 - p) / w, -4, 4)  # bornage : stabilité numérique
            tree = DecisionTreeRegressor(max_depth=self.max_depth,
                                         random_state=self.random_state)
            tree.fit(X, z, sample_weight=w)
            F += self.learning_rate * 0.5 * tree.predict(X)
            self.estimators_.append(tree)
        return self

    def decision_function(self, X):
        X = np.asarray(X, dtype=float)
        return sum(self.learning_rate * 0.5 * t.predict(X)
                   for t in self.estimators_)

    def predict_proba(self, X):
        p1 = 1.0 / (1.0 + np.exp(-2.0 * self.decision_function(X)))
        return np.column_stack([1 - p1, p1])

    def predict(self, X):
        return self.classes_[(self.decision_function(X) > 0).astype(int)]


# ---------------------------------------------------------------------------
# Les 15 variantes
# ---------------------------------------------------------------------------
def _simple_learners(rs):
    """Modèles simples et variés (niveau 0 du Classical Stacking)."""
    return [
        ("dt", DecisionTreeClassifier(max_depth=5, random_state=rs)),
        ("knn", KNeighborsClassifier(n_neighbors=7)),
        ("svm", SVC(probability=True, random_state=rs)),
        ("nb", GaussianNB()),
        ("lr", LogisticRegression(max_iter=2000)),
    ]


def _strong_learners(rs):
    """Modèles d'ensemble (niveau 0 du Two-Level Stacking)."""
    return [
        ("rf", RandomForestClassifier(n_estimators=200, random_state=rs)),
        ("et", ExtraTreesClassifier(n_estimators=200, random_state=rs)),
        ("gb", GradientBoostingClassifier(random_state=rs)),
        ("xgb", XGBClassifier(n_estimators=200, max_depth=3,
                              eval_metric="logloss", random_state=rs,
                              n_jobs=1)),
    ]


def get_models(multiclass=False, rs=RANDOM_STATE):
    """Retourne {nom: (famille, estimateur, grille d'hyperparamètres)}.

    Les grilles sont volontairement petites (GridSearchCV teste toutes les
    combinaisons) et portent sur les hyperparamètres les plus influents.
    """
    meta = LogisticRegression(max_iter=2000)
    logit = LogitBoostClassifier(random_state=rs)
    if multiclass:
        logit = OneVsRestClassifier(logit)
    logit_prefix = "estimator__" if multiclass else ""

    models = {
        # ----------------------------- BAGGING -----------------------------
        "Classical Bagging": ("Bagging", BaggingClassifier(
            estimator=DecisionTreeClassifier(random_state=rs),
            random_state=rs, n_jobs=1),
            {"n_estimators": [50, 100, 200], "max_samples": [0.7, 1.0]}),

        "Decision Tree": ("Bagging", DecisionTreeClassifier(random_state=rs),
            {"max_depth": [3, 5, 8, None], "min_samples_leaf": [1, 5, 10]}),

        "Dagging": ("Bagging", DaggingClassifier(random_state=rs),
            {"n_estimators": [3, 5, 10]}),

        "Random Forest": ("Bagging", RandomForestClassifier(
            random_state=rs, n_jobs=1),
            {"n_estimators": [100, 300], "max_depth": [None, 8],
             "max_features": ["sqrt", 0.5]}),

        "Extra Trees": ("Bagging", ExtraTreesClassifier(
            random_state=rs, n_jobs=1),
            {"n_estimators": [100, 300], "max_depth": [None, 8],
             "max_features": ["sqrt", 0.5]}),

        # Random Subspace = Bagging sur les VARIABLES (pas sur les lignes)
        "Random Subspace": ("Bagging", BaggingClassifier(
            estimator=DecisionTreeClassifier(random_state=rs),
            bootstrap=False, max_samples=1.0, random_state=rs, n_jobs=1),
            {"n_estimators": [50, 100, 200], "max_features": [0.5, 0.7]}),

        # ----------------------------- BOOSTING ----------------------------
        # "Classical Boosting" = Gradient Boosting de Friedman (2001)
        "Classical Boosting": ("Boosting", GradientBoostingClassifier(
            random_state=rs),
            {"n_estimators": [100, 200], "learning_rate": [0.05, 0.1],
             "max_depth": [2, 3]}),

        "AdaBoost": ("Boosting", AdaBoostClassifier(random_state=rs),
            {"n_estimators": [50, 100, 200], "learning_rate": [0.1, 0.5, 1.0]}),

        "CatBoost": ("Boosting", None if CatBoostClassifier is None else
            CatBoostClassifier(random_seed=rs, verbose=0, thread_count=1),
            {"iterations": [200, 500], "depth": [4, 6],
             "learning_rate": [0.05, 0.1]}),

        "XGBoost": ("Boosting", XGBClassifier(
            eval_metric="logloss", random_state=rs, n_jobs=1),
            {"n_estimators": [100, 200], "max_depth": [3, 5],
             "learning_rate": [0.05, 0.1]}),

        "LightGBM": ("Boosting", None if LGBMClassifier is None else
            LGBMClassifier(random_state=rs, verbose=-1, n_jobs=1),
            {"n_estimators": [100, 200], "num_leaves": [15, 31],
             "learning_rate": [0.05, 0.1]}),

        "LogitBoost": ("Boosting", logit,
            {f"{logit_prefix}n_estimators": [50, 100, 200],
             f"{logit_prefix}learning_rate": [0.1, 0.5]}),

        # ----------------------------- STACKING ----------------------------
        # Classical : modèles simples hétérogènes -> régression logistique
        "Classical Stacking": ("Stacking", StackingClassifier(
            estimators=_simple_learners(rs), final_estimator=meta, cv=5),
            {"final_estimator__C": [0.1, 1.0, 10.0]}),

        # Two-Level : modèles d'ensemble forts -> régression logistique, le
        # méta-modèle voyant aussi les variables d'origine (passthrough)
        "Two-Level Stacking": ("Stacking", StackingClassifier(
            estimators=_strong_learners(rs), final_estimator=meta, cv=5,
            passthrough=True),
            {"final_estimator__C": [0.1, 1.0, 10.0]}),

        # Multi-Level : 3 niveaux. Niveau 1 = les deux stackings précédents,
        # niveau 2 = régression logistique qui combine leurs sorties.
        # Pas de grille : déjà très coûteux (CV imbriquées).
        "Multi-Level Stacking": ("Stacking", StackingClassifier(
            estimators=[
                ("stack_simple", StackingClassifier(
                    estimators=_simple_learners(rs), final_estimator=meta,
                    cv=3)),
                ("stack_strong", StackingClassifier(
                    estimators=_strong_learners(rs), final_estimator=meta,
                    cv=3)),
            ], final_estimator=meta, cv=3), {}),
    }

    missing = [n for n, (_, est, _) in models.items() if est is None]
    if missing:
        warnings.warn(f"Bibliothèque non installée, modèles ignorés : {missing}")
    return {n: v for n, v in models.items() if v[1] is not None}
