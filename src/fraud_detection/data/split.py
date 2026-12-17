"""Étape DVC `split` : découpage temporel train / valid / test selon la colonne `month`.

Un découpage aléatoire surestimerait les performances : en production, le
modèle prédit toujours des demandes futures, avec une distribution qui dérive.
"""

from __future__ import annotations

import pandas as pd

from fraud_detection.config import load_params, resolve


def temporal_split(df: pd.DataFrame, split_params: dict, time_col: str = "month") -> dict:
    return {
        name: df[df[time_col].isin(split_params[f"{name}_months"])].reset_index(drop=True)
        for name in ("train", "valid", "test")
    }


def main() -> None:
    params = load_params()
    df = pd.read_csv(resolve(params["data"]["raw_path"]))
    out_dir = resolve(params["data"]["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    target = params["data"]["target"]
    for name, part in temporal_split(df, params["split"], params["data"]["time_col"]).items():
        if part.empty:
            raise ValueError(f"Le jeu {name} est vide : vérifier split.{name}_months")
        part.to_parquet(out_dir / f"{name}.parquet", index=False)
        print(f"{name:5s} : {len(part):>8} lignes, fraude {part[target].mean():.3%}")


if __name__ == "__main__":
    main()
