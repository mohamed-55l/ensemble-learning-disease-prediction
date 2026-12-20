"""Figures communes à tous les notebooks (même style pour tout le rapport)."""
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import RocCurveDisplay

PALETTE = {"Bagging": "#2a9d8f", "Boosting": "#e76f51", "Stacking": "#264653"}


def metric_bars(results, metric="F1", title=""):
    """Score de chaque variante, trié, coloré par famille."""
    r = results.sort_values(metric)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(r["Model"], r[metric], color=r["Family"].map(PALETTE))
    for i, v in enumerate(r[metric]):
        ax.text(v + 0.003, i, f"{v:.3f}", va="center", fontsize=8)
    lo = max(0, r[metric].min() - 0.1)
    ax.set_xlim(lo, min(1.0, r[metric].max() + 0.05))
    ax.set_xlabel(f"{metric} (jeu de test)")
    ax.set_title(title or f"{metric} des 15 variantes")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in PALETTE.values()]
    ax.legend(handles, PALETTE.keys(), loc="lower right")
    fig.tight_layout()
    return fig


def confusion_grid(cms, class_names, title=""):
    """Matrices de confusion de toutes les variantes."""
    n, cols = len(cms), 5
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 2.8))
    for ax, (name, cm) in zip(axes.flat, cms.items()):
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=class_names, yticklabels=class_names)
        ax.set_title(name, fontsize=9)
        ax.set_xlabel("Prédit", fontsize=8)
        ax.set_ylabel("Réel", fontsize=8)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    return fig


def roc_curves(fitted, names, X_test, y_test, title=""):
    """Courbes ROC de quelques modèles choisis (binaire uniquement)."""
    fig, ax = plt.subplots(figsize=(6, 5))
    for name in names:
        RocCurveDisplay.from_estimator(fitted[name], X_test, y_test,
                                       name=name, ax=ax)
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Hasard (AUC = 0.5)")
    ax.set_title(title or "Courbes ROC")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def ours_vs_paper(comparison, metric="F1", title=""):
    """Barres côte à côte : notre score vs score publié dans l'article."""
    c = comparison.sort_values(metric)
    y = np.arange(len(c))
    fig, ax = plt.subplots(figsize=(8, 6.5))
    ax.barh(y - 0.2, c[metric], height=0.4, label="Notre implémentation",
            color="#2a9d8f")
    ax.barh(y + 0.2, c[f"Paper_{metric}"], height=0.4, label="Article",
            color="#bdbdbd")
    ax.set_yticks(y, c["Model"])
    ax.set_xlim(max(0, min(c[metric].min(), c[f"Paper_{metric}"].min()) - 0.1),
                1.0)
    ax.set_xlabel(metric)
    ax.set_title(title or f"{metric} : nos résultats vs l'article")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig
