"""Étape DVC `evaluate` : évaluation sur les mois de test (jamais vus).

Le seuil est celui choisi sur la validation (pas recalé sur le test) : on mesure
donc honnêtement si la contrainte FPR <= 5 % tient dans le temps.

Sorties :
- reports/metrics.json           (métriques DVC : `dvc metrics show / diff`)
- reports/plots/roc.csv, pr.csv  (courbes DVC : `dvc plots show`)
- métriques ajoutées au run MLflow de l'entraînement
"""

from __future__ import annotations

import json
import os

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from fraud_detection.config import (
    METADATA_PATH,
    MODEL_PATH,
    REPORTS_DIR,
    load_params,
    resolve,
    write_json,
)
from fraud_detection.metrics import fpr_by_group, ranking_metrics, threshold_metrics


def evaluate(params: dict, pipeline, test_df: pd.DataFrame, threshold: float) -> dict:
    target, time_col = params["data"]["target"], params["data"]["time_col"]
    target_fpr = params["evaluation"]["target_fpr"]
    fair = params["evaluation"]["fairness"]

    y = test_df[target].to_numpy()
    scores = pipeline.predict_proba(test_df.drop(columns=[target]))[:, 1]

    groups = np.where(
        test_df[fair["attribute"]] >= fair["threshold"],
        f">={fair['threshold']}",
        f"<{fair['threshold']}",
    )
    fairness = fpr_by_group(y, scores, groups, threshold)

    by_month = {}
    for month in sorted(test_df[time_col].unique()):
        mask = (test_df[time_col] == month).to_numpy()
        if y[mask].sum() == 0:
            continue
        by_month[int(month)] = {
            **ranking_metrics(y[mask], scores[mask], target_fpr),
            "fpr": threshold_metrics(y[mask], scores[mask], threshold)["fpr"],
        }

    return {
        "test": {
            **ranking_metrics(y, scores, target_fpr),
            **threshold_metrics(y, scores, threshold),
            "n_rows": int(len(y)),
            "fraud_rate": float(y.mean()),
        },
        "fairness": {"attribute": fair["attribute"], **fairness},
        "by_month": by_month,
        "_scores": scores,
        "_y": y,
    }


def save_curves(y, scores, out_dir) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fpr, tpr, _ = roc_curve(y, scores)
    grid = np.linspace(0, 1, 201)
    pd.DataFrame({"fpr": grid, "tpr": np.interp(grid, fpr, tpr)}).to_csv(
        out_dir / "roc.csv", index=False
    )

    precision, recall, _ = precision_recall_curve(y, scores)
    order = np.argsort(recall)
    pd.DataFrame(
        {"recall": grid, "precision": np.interp(grid, recall[order], precision[order])}
    ).to_csv(out_dir / "pr.csv", index=False)


def main() -> None:
    params = load_params()
    pipeline = joblib.load(MODEL_PATH)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    test_df = pd.read_parquet(resolve(params["data"]["processed_dir"]) / "test.parquet")

    results = evaluate(params, pipeline, test_df, metadata["threshold"])
    scores, y = results.pop("_scores"), results.pop("_y")
    write_json(results, REPORTS_DIR / "metrics.json")
    save_curves(y, scores, REPORTS_DIR / "plots")

    try:
        mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
        with mlflow.start_run(run_id=metadata["mlflow_run_id"]):
            mlflow.log_metrics({f"test_{k}": v for k, v in results["test"].items()})
            mlflow.log_metric("test_fairness_fpr_ratio", results["fairness"]["fpr_ratio"])
            mlflow.log_artifact(str(REPORTS_DIR / "metrics.json"))
    except Exception as exc:
        print(f"[WARN] Métriques non envoyées à MLflow : {exc}")

    t, f = results["test"], results["fairness"]
    print(
        f"Test : ROC AUC={t['roc_auc']:.4f}  PR AUC={t['pr_auc']:.4f}  "
        f"TPR@5%FPR={t['tpr_at_5pct_fpr']:.4f}  FPR réel au seuil={t['fpr']:.4f}  "
        f"équité (ratio FPR)={f['fpr_ratio']:.3f}"
    )


if __name__ == "__main__":
    main()
