"""Étape DVC `validate` : contrôle qualité des données brutes avant tout entraînement.

Bloquant (code de sortie 1) : colonnes manquantes, cible non binaire, mois hors
plage, valeurs hors bornes, NaN inattendus, taux de fraude aberrant.
Non bloquant (warnings) : catégories inconnues, colonnes en plus.
"""

from __future__ import annotations

import sys

import pandas as pd

from fraud_detection.config import REPORTS_DIR, load_params, resolve, write_json
from fraud_detection.schema import ALL_COLUMNS, CATEGORIES, NUMERIC_RANGES, TARGET, TIME_COL


def validate(df: pd.DataFrame) -> dict:
    errors: list[str] = []
    warnings: list[str] = []

    missing_cols = [c for c in ALL_COLUMNS if c not in df.columns]
    if missing_cols:
        errors.append(f"Colonnes manquantes : {missing_cols}")
    extra = [c for c in df.columns if c not in ALL_COLUMNS]
    if extra:
        warnings.append(f"Colonnes inattendues (ignorées) : {extra}")

    present = [c for c in ALL_COLUMNS if c in df.columns]
    nulls = df[present].isna().sum()
    nulls = nulls[nulls > 0]
    if not nulls.empty:
        errors.append(f"Valeurs NaN (BAF code les manquants par -1) : {nulls.to_dict()}")

    if TARGET in df.columns:
        bad = set(df[TARGET].dropna().unique()) - {0, 1}
        if bad:
            errors.append(f"La cible {TARGET} contient des valeurs non binaires : {sorted(bad)}")

    if TIME_COL in df.columns and not df[TIME_COL].between(0, 7).all():
        errors.append(f"{TIME_COL} doit être compris entre 0 et 7")

    for col, (lo, hi) in NUMERIC_RANGES.items():
        if col not in df.columns:
            continue
        s = df[col]
        if not pd.api.types.is_numeric_dtype(s):
            errors.append(f"{col} devrait être numérique (dtype={s.dtype})")
            continue
        n_bad = 0
        if lo is not None:
            n_bad += int((s < lo).sum())
        if hi is not None:
            n_bad += int((s > hi).sum())
        if n_bad:
            errors.append(f"{col} : {n_bad} valeurs hors de [{lo}, {hi}]")

    for col, allowed in CATEGORIES.items():
        if col in df.columns:
            unknown = set(df[col].dropna().unique()) - set(allowed)
            if unknown:
                warnings.append(f"{col} : catégories inconnues {sorted(unknown)}")

    stats = {"n_rows": len(df), "n_cols": df.shape[1]}
    if TARGET in df.columns and len(df):
        rate = float(df[TARGET].mean())
        stats["fraud_rate"] = rate
        if not 0.001 <= rate <= 0.2:
            errors.append(f"Taux de fraude aberrant : {rate:.4f}")
    if TIME_COL in df.columns:
        by_month = df.groupby(TIME_COL)[TARGET].agg(["size", "mean"]) if TARGET in df else None
        if by_month is not None:
            stats["by_month"] = {
                int(m): {"n_rows": int(r["size"]), "fraud_rate": float(r["mean"])}
                for m, r in by_month.iterrows()
            }

    return {"valid": not errors, "errors": errors, "warnings": warnings, "stats": stats}


def main() -> None:
    params = load_params()
    raw_path = resolve(params["data"]["raw_path"])
    df = pd.read_csv(raw_path)
    report = validate(df)
    write_json(report, REPORTS_DIR / "data_validation.json")

    for w in report["warnings"]:
        print(f"[WARN] {w}")
    for e in report["errors"]:
        print(f"[ERREUR] {e}")
    if not report["valid"]:
        sys.exit(1)
    print(
        f"Données valides : {report['stats']['n_rows']} lignes, "
        f"taux de fraude {report['stats'].get('fraud_rate', 0):.4%}"
    )


if __name__ == "__main__":
    main()
