"""Étape DVC `train` : entraînement LightGBM + suivi MLflow.

- early stopping sur le mois de validation ;
- seuil de décision choisi sur la validation pour respecter FPR <= 5 % ;
- artefact unique (prétraitement + modèle) sauvegardé dans models/model.joblib,
  journalisé dans MLflow et enregistré dans le Model Registry.

La variable d'environnement MLFLOW_TRACKING_URI permet de pointer vers un
serveur distant (docker compose, DagsHub...). Par défaut : sqlite:///mlflow.db.
"""

from __future__ import annotations

import os
import subprocess
from datetime import datetime, timezone

import joblib
import lightgbm as lgb
import mlflow
import pandas as pd
from lightgbm import LGBMClassifier

from fraud_detection.config import (
    METADATA_PATH,
    MODEL_PATH,
    REPORTS_DIR,
    load_params,
    resolve,
    write_json,
)
from fraud_detection.features import assemble_pipeline, build_preprocessor, feature_columns
from fraud_detection.metrics import ranking_metrics, threshold_at_fpr, threshold_metrics


def train_model(params: dict, train_df: pd.DataFrame, valid_df: pd.DataFrame):
    """Entraîne le pipeline et renvoie (pipeline, infos d'entraînement)."""
    target = params["data"]["target"]
    target_fpr = params["evaluation"]["target_fpr"]
    X_train, y_train = train_df.drop(columns=[target]), train_df[target]
    X_valid, y_valid = valid_df.drop(columns=[target]), valid_df[target]

    preprocessor = build_preprocessor(params, list(X_train.columns)).set_output(transform="pandas")
    Xt_train = preprocessor.fit_transform(X_train)
    Xt_valid = preprocessor.transform(X_valid)

    # metric="auc" remplace la logloss par défaut : l'early stopping ne suit que l'AUC.
    # (avec scale_pos_weight, la logloss se dégrade dès les premiers arbres alors que
    # le classement s'améliore encore : l'entraînement s'arrêtait à tort au 2e arbre)
    model = LGBMClassifier(**{"metric": "auc", **params["model"]["params"]})
    model.fit(
        Xt_train,
        y_train,
        eval_X=Xt_valid,
        eval_y=y_valid,
        callbacks=[
            lgb.early_stopping(params["model"]["early_stopping_rounds"], verbose=False),
            lgb.log_evaluation(0),
        ],
    )

    pipeline = assemble_pipeline(preprocessor, model)
    valid_scores = pipeline.predict_proba(X_valid)[:, 1]
    threshold = threshold_at_fpr(y_valid, valid_scores, target_fpr)

    valid_metrics = {
        **ranking_metrics(y_valid, valid_scores, target_fpr),
        **threshold_metrics(y_valid, valid_scores, threshold),
    }
    importance = (
        pd.DataFrame(
            {
                "feature": model.feature_name_,
                "importance": model.booster_.feature_importance("gain"),
            }
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    numeric, categorical = feature_columns(params, list(X_train.columns))
    info = {
        "threshold": threshold,
        "best_iteration": int(model.best_iteration_ or model.n_estimators),
        "valid_metrics": valid_metrics,
        "importance": importance,
        "input_features": numeric + categorical,
    }
    return pipeline, info


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        )
        return out.stdout.strip() or None
    except Exception:
        return None


def _log_model(pipeline, X_sample: pd.DataFrame, registered_name: str) -> None:
    """Journalise le pipeline dans MLflow et l'enregistre dans le Model Registry."""
    # Les colonnes entières restent entières : BAF code les manquants par -1, jamais par NaN
    signature = mlflow.models.infer_signature(X_sample, pipeline.predict_proba(X_sample)[:, 1])
    mlflow.sklearn.log_model(
        pipeline,
        name="model",
        registered_model_name=registered_name,
        signature=signature,
        input_example=X_sample.head(3),
        # le format par défaut (skops) refuse les classes maison comme NegativeToNaN
        serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
    )


def main() -> None:
    params = load_params()
    processed = resolve(params["data"]["processed_dir"])
    train_df = pd.read_parquet(processed / "train.parquet")
    valid_df = pd.read_parquet(processed / "valid.parquet")
    target, time_col = params["data"]["target"], params["data"]["time_col"]

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment(params["mlflow"]["experiment_name"])

    with mlflow.start_run(run_name=f"lgbm-{datetime.now():%Y%m%d-%H%M%S}") as run:
        mlflow.set_tags({"git_commit": _git_commit() or "unknown", "stage": "train"})
        mlflow.log_params({f"model.{k}": v for k, v in params["model"]["params"].items()})
        mlflow.log_params(
            {
                "split.train_months": params["split"]["train_months"],
                "split.valid_months": params["split"]["valid_months"],
                "evaluation.target_fpr": params["evaluation"]["target_fpr"],
                "n_train_rows": len(train_df),
                "train_fraud_rate": round(float(train_df[target].mean()), 5),
            }
        )

        pipeline, info = train_model(params, train_df, valid_df)

        mlflow.log_param("best_iteration", info["best_iteration"])
        mlflow.log_metrics({f"valid_{k}": v for k, v in info["valid_metrics"].items()})

        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipeline, MODEL_PATH)
        metadata = {
            "model_version": datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S"),
            "mlflow_run_id": run.info.run_id,
            "git_commit": _git_commit(),
            "threshold": info["threshold"],
            "target_fpr": params["evaluation"]["target_fpr"],
            "train_months": params["split"]["train_months"],
            "best_iteration": info["best_iteration"],
            "input_features": info["input_features"],
            "valid_metrics": info["valid_metrics"],
        }
        write_json(metadata, METADATA_PATH)
        write_json(info["valid_metrics"], REPORTS_DIR / "train_metrics.json")

        importance_path = REPORTS_DIR / "feature_importance.csv"
        info["importance"].to_csv(importance_path, index=False)
        mlflow.log_artifact(str(importance_path))
        mlflow.log_artifact(str(METADATA_PATH))

        X_sample = valid_df.drop(columns=[target, time_col]).head(100)
        try:
            _log_model(pipeline, X_sample, params["mlflow"]["registered_model_name"])
        except Exception as exc:  # le pipeline DVC ne doit pas échouer à cause du registry
            print(f"[WARN] Échec de la journalisation du modèle dans MLflow : {exc}")

    vm = info["valid_metrics"]
    print(
        f"Validation : ROC AUC={vm['roc_auc']:.4f}  PR AUC={vm['pr_auc']:.4f}  "
        f"TPR@5%FPR={vm['tpr_at_5pct_fpr']:.4f}  seuil={info['threshold']:.4f}"
    )


if __name__ == "__main__":
    main()
