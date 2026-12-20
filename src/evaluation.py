"""
Protocole expérimental commun (identique pour les 16 jeux de données).

1. Séparation stratifiée train (80 %) / test (20 %).
   Le jeu de test n'est JAMAIS utilisé pour choisir un modèle : il sert
   uniquement à l'évaluation finale (estimation honnête de la généralisation).
2. Sur le train : réglage des hyperparamètres par GridSearchCV avec
   validation croisée stratifiée à 5 folds (comme dans l'article).
   Critère : F1-score (plus robuste que l'accuracy si les classes sont
   déséquilibrées, ex. D4, D6, D10).
3. La normalisation (StandardScaler) est dans un Pipeline : elle est apprise
   sur les folds d'entraînement uniquement, donc pas de fuite de données.
4. Évaluation sur le test : les 6 mesures de l'article (Accuracy, Precision,
   Recall, F1, AUC, AUPRC) + matrice de confusion.
"""
import os
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, label_binarize

from .ensemble_models import RANDOM_STATE, get_models

TEST_SIZE = 0.2
CV_FOLDS = 5

# Masque les avertissements de convergence dans les processus parallèles
os.environ.setdefault("PYTHONWARNINGS", "ignore")


def split(X, y):
    """Séparation stratifiée train/test reproductible."""
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y,
                            random_state=RANDOM_STATE)


def compute_metrics(y_true, y_pred, y_proba, classes):
    """Les 6 mesures de l'article. Multiclasse : moyenne pondérée."""
    binary = len(classes) == 2
    avg = "binary" if binary else "weighted"
    m = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, average=avg,
                                     zero_division=0),
        "Recall": recall_score(y_true, y_pred, average=avg, zero_division=0),
        "F1": f1_score(y_true, y_pred, average=avg, zero_division=0),
    }
    if binary:
        m["AUC"] = roc_auc_score(y_true, y_proba[:, 1])
        m["AUPRC"] = average_precision_score(y_true, y_proba[:, 1])
    else:
        Y = label_binarize(y_true, classes=classes)
        m["AUC"] = roc_auc_score(Y, y_proba, average="weighted",
                                 multi_class="ovr")
        m["AUPRC"] = average_precision_score(Y, y_proba, average="weighted")
    return m


def run_all_models(X_train, y_train, X_test, y_test, models=None,
                   verbose=True):
    """Règle, entraîne et évalue chaque variante.

    Retourne (DataFrame des résultats, dict des modèles entraînés,
              dict des matrices de confusion).
    """
    classes = np.unique(y_train)
    multiclass = len(classes) > 2
    models = models or get_models(multiclass=multiclass)
    scoring = "f1_weighted" if multiclass else "f1"
    cv = StratifiedKFold(CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    rows, fitted, cms = [], {}, {}
    for name, (family, estimator, grid) in models.items():
        t0 = time.perf_counter()
        pipe = Pipeline([("scaler", StandardScaler()), ("model", estimator)])
        grid = {f"model__{k}": v for k, v in grid.items()}
        search = GridSearchCV(pipe, grid or {"scaler": [StandardScaler()]},
                              scoring=scoring, cv=cv, n_jobs=-1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            search.fit(X_train, y_train)
        best = search.best_estimator_
        y_pred = best.predict(X_test)
        y_proba = best.predict_proba(X_test)
        elapsed = time.perf_counter() - t0

        metrics = compute_metrics(y_test, y_pred, y_proba, classes)
        cv_std = search.cv_results_["std_test_score"][search.best_index_]
        params = {k.replace("model__", ""): v
                  for k, v in search.best_params_.items() if k != "scaler"}
        rows.append({"Model": name, "Family": family, **metrics,
                     "CV_F1_mean": search.best_score_, "CV_F1_std": cv_std,
                     "Time_s": elapsed, "Best_params": params})
        fitted[name] = best
        cms[name] = confusion_matrix(y_test, y_pred, labels=classes)
        if verbose:
            print(f"{name:<22} Acc={metrics['Accuracy']:.3f}  "
                  f"F1={metrics['F1']:.3f}  AUC={metrics['AUC']:.3f}  "
                  f"(CV F1={search.best_score_:.3f}±{cv_std:.3f}, "
                  f"{elapsed:.1f}s)")
    return pd.DataFrame(rows), fitted, cms


def family_summary(results):
    """Meilleur score de chaque famille (comme les Tables 4, 6, 8, 10)."""
    metrics = ["Accuracy", "Precision", "Recall", "F1", "AUC", "AUPRC"]
    return results.groupby("Family")[metrics].max().round(3)
