"""Métriques adaptées à la fraude (classe très déséquilibrée, ~1 %).

L'accuracy n'a pas de sens ici (prédire "jamais fraude" donne 99 %). On suit :
- ROC AUC et PR AUC (average precision) : qualité du classement ;
- TPR à FPR fixé (5 %) : métrique du papier BAF, liée à une contrainte métier
  (la banque accepte de bloquer au plus 5 % des clients légitimes) ;
- équité : rapport des taux de faux positifs entre groupes d'âge
  (predictive equality), l'objectif de conception du dataset BAF.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def threshold_at_fpr(y_true, scores, target_fpr: float = 0.05) -> float:
    """Seuil le plus bas dont le taux de faux positifs reste <= target_fpr."""
    fpr, _, thresholds = roc_curve(y_true, scores)
    idx = int(np.searchsorted(fpr, target_fpr, side="right") - 1)
    idx = max(idx, 1) if len(thresholds) > 1 else 0  # thresholds[0] vaut +inf
    return float(thresholds[idx])


def tpr_at_fpr(y_true, scores, target_fpr: float = 0.05) -> float:
    fpr, tpr, _ = roc_curve(y_true, scores)
    return float(np.interp(target_fpr, fpr, tpr))


def threshold_metrics(y_true, scores, threshold: float) -> dict:
    y_true = np.asarray(y_true)
    y_pred = (np.asarray(scores) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "fpr": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def ranking_metrics(y_true, scores, target_fpr: float = 0.05) -> dict:
    return {
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "pr_auc": float(average_precision_score(y_true, scores)),
        f"tpr_at_{int(target_fpr * 100)}pct_fpr": tpr_at_fpr(y_true, scores, target_fpr),
    }


def fpr_by_group(y_true, scores, groups, threshold: float) -> dict:
    """Taux de faux positifs par groupe et rapport min/max (1 = parfaitement équitable)."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(scores) >= threshold
    groups = np.asarray(groups)
    rates = {}
    for g in np.unique(groups):
        neg = (groups == g) & (y_true == 0)
        rates[str(g)] = float(y_pred[neg].mean()) if neg.any() else 0.0
    values = list(rates.values())
    ratio = min(values) / max(values) if values and max(values) > 0 else 1.0
    return {"fpr_by_group": rates, "fpr_ratio": float(ratio)}
