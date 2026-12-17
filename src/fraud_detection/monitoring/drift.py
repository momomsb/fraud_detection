"""Détection de dérive (data drift) par le Population Stability Index (PSI).

On compare la distribution de chaque variable (et du score du modèle) entre une
référence (données d'entraînement) et des données récentes : le jeu de test
(mois 6-7) ou les requêtes journalisées par l'API en production.

Lecture usuelle du PSI : < 0.1 stable, 0.1-0.25 à surveiller, > 0.25 dérive.

Usage :
    python -m fraud_detection.monitoring.drift                       # train vs test
    python -m fraud_detection.monitoring.drift --current logs/predictions.jsonl
    python -m fraud_detection.monitoring.drift --fail-on-alert       # code 1 si dérive
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from fraud_detection.config import MODEL_PATH, REPORTS_DIR, load_params, resolve, write_json

EPS = 1e-4


def _psi_from_counts(ref_counts: np.ndarray, cur_counts: np.ndarray) -> float:
    p = np.clip(ref_counts / max(ref_counts.sum(), 1), EPS, None)
    q = np.clip(cur_counts / max(cur_counts.sum(), 1), EPS, None)
    return float(np.sum((q - p) * np.log(q / p)))


def psi_categorical(ref: pd.Series, cur: pd.Series) -> float:
    ref, cur = ref.astype(str), cur.astype(str)
    cats = sorted(set(ref.unique()) | set(cur.unique()))
    ref_counts = ref.value_counts().reindex(cats, fill_value=0).to_numpy()
    cur_counts = cur.value_counts().reindex(cats, fill_value=0).to_numpy()
    return _psi_from_counts(ref_counts, cur_counts)


def psi_numeric(ref: pd.Series, cur: pd.Series, bins: int = 10) -> float:
    """PSI sur des bins de quantiles de la référence, avec un bin dédié aux manquants."""
    ref, cur = ref.astype(float), cur.astype(float)
    ref_valid, cur_valid = ref.dropna().to_numpy(), cur.dropna().to_numpy()
    if len(ref_valid) == 0:
        return 0.0
    edges = np.unique(np.quantile(ref_valid, np.linspace(0, 1, bins + 1)))
    if len(edges) <= 2:  # variable quasi constante ou binaire : traitée comme catégorielle
        return psi_categorical(ref.fillna(-999), cur.fillna(-999))
    edges[0], edges[-1] = -np.inf, np.inf
    ref_counts = np.append(np.histogram(ref_valid, edges)[0], ref.isna().sum())
    cur_counts = np.append(np.histogram(cur_valid, edges)[0], cur.isna().sum())
    return _psi_from_counts(ref_counts, cur_counts)


def _status(psi: float, warning: float, alert: float) -> str:
    return "alert" if psi >= alert else "warning" if psi >= warning else "ok"


def drift_report(params: dict, reference: pd.DataFrame, current: pd.DataFrame, model=None) -> dict:
    mon, feats = params["monitoring"], params["features"]
    categorical = set(feats["categorical"])
    excluded = {params["data"]["target"], params["data"]["time_col"], *feats["drop"]}
    columns = [c for c in reference.columns if c in current.columns and c not in excluded]

    def prepare(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        for col in feats["missing_as_negative"]:
            if col in df:
                df[col] = df[col].astype(float).mask(df[col] < 0)
        return df

    ref, cur = prepare(reference), prepare(current)
    features = {}
    for col in columns:
        psi = (
            psi_categorical(ref[col], cur[col])
            if col in categorical
            else psi_numeric(ref[col], cur[col], mon["psi_bins"])
        )
        features[col] = {
            "psi": round(psi, 5),
            "status": _status(psi, mon["psi_warning"], mon["psi_alert"]),
        }

    report = {
        "n_reference": len(reference),
        "n_current": len(current),
        "features": dict(sorted(features.items(), key=lambda kv: -kv[1]["psi"])),
    }
    if model is not None:
        ref_scores = pd.Series(model.predict_proba(reference)[:, 1])
        cur_scores = pd.Series(model.predict_proba(current)[:, 1])
        psi = psi_numeric(ref_scores, cur_scores, mon["psi_bins"])
        report["prediction"] = {
            "psi": round(psi, 5),
            "status": _status(psi, mon["psi_warning"], mon["psi_alert"]),
            "mean_score_reference": float(ref_scores.mean()),
            "mean_score_current": float(cur_scores.mean()),
        }
    statuses = [f["status"] for f in features.values()]
    report["summary"] = {
        "n_alert": statuses.count("alert"),
        "n_warning": statuses.count("warning"),
        "drift_detected": statuses.count("alert") > 0
        or report.get("prediction", {}).get("status") == "alert",
    }
    return report


def to_html(report: dict) -> str:
    colors = {"ok": "#2e7d32", "warning": "#ef6c00", "alert": "#c62828"}
    rows = "".join(
        f"<tr><td>{html.escape(name)}</td><td>{v['psi']:.4f}</td>"
        f"<td style='color:{colors[v['status']]};font-weight:600'>{v['status']}</td></tr>"
        for name, v in report["features"].items()
    )
    pred = report.get("prediction")
    pred_html = (
        f"<p>Score du modèle : PSI = {pred['psi']:.4f} ({pred['status']}), score moyen "
        f"{pred['mean_score_reference']:.4f} → {pred['mean_score_current']:.4f}</p>"
        if pred
        else ""
    )
    s = report["summary"]
    return f"""<!DOCTYPE html><html lang="fr"><head><meta charset="utf-8">
<title>Rapport de dérive</title>
<style>body{{font-family:system-ui,sans-serif;max-width:760px;margin:2rem auto;color:#222}}
table{{border-collapse:collapse;width:100%}}
td,th{{border-bottom:1px solid #ddd;padding:6px 8px;text-align:left}}
th{{background:#f5f5f5}}</style></head><body>
<h1>Rapport de dérive (PSI)</h1>
<p>Référence : {report["n_reference"]} lignes. Données courantes : {report["n_current"]} lignes.</p>
<p><b>{s["n_alert"]}</b> variable(s) en alerte, <b>{s["n_warning"]}</b> à surveiller.
Dérive détectée : <b>{"oui" if s["drift_detected"] else "non"}</b>.</p>
{pred_html}
<table><tr><th>Variable</th><th>PSI</th><th>Statut</th></tr>{rows}</table>
</body></html>"""


def load_table(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix == ".jsonl":  # journal de prédictions de l'API
        records = [
            json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line
        ]
        return pd.DataFrame([r["features"] for r in records])
    return pd.read_csv(path)


def main() -> None:
    params = load_params()
    processed = resolve(params["data"]["processed_dir"])
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--reference", default=str(processed / "train.parquet"))
    parser.add_argument("--current", default=str(processed / "test.parquet"))
    parser.add_argument("--out-dir", default=str(REPORTS_DIR))
    parser.add_argument("--fail-on-alert", action="store_true")
    args = parser.parse_args()

    reference, current = load_table(Path(args.reference)), load_table(Path(args.current))
    model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
    report = drift_report(params, reference, current, model)

    out_dir = Path(args.out_dir)
    write_json(report, out_dir / "drift_report.json")
    (out_dir / "drift_report.html").write_text(to_html(report), encoding="utf-8")

    s = report["summary"]
    top = list(report["features"].items())[:5]
    print(f"Dérive : {s['n_alert']} alerte(s), {s['n_warning']} warning(s). Top PSI :")
    for name, v in top:
        print(f"  {name:35s} {v['psi']:.4f}  {v['status']}")
    if args.fail_on_alert and s["drift_detected"]:
        print("Dérive détectée : réentraînement recommandé.")
        sys.exit(1)


if __name__ == "__main__":
    main()
