"""Téléchargement de Base.csv (BAF, NeurIPS 2022) depuis Kaggle.

Prérequis : être authentifié auprès de Kaggle, au choix :
    kaggle auth login                      (connexion dans le navigateur)
    $env:KAGGLE_API_TOKEN = "<token>"      (token de https://www.kaggle.com/settings/api)

Usage :
    python -m fraud_detection.data.download
Puis versionner le fichier avec DVC :
    dvc add data/raw/Base.csv
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

from fraud_detection.config import resolve

KAGGLE_DATASET = "sgpjesus/bank-account-fraud-dataset-neurips-2022"
FILE_NAME = "Base.csv"


def download(out_dir: Path) -> Path:
    from kaggle.api.kaggle_api_extended import KaggleApi  # import tardif : nécessite le token

    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / FILE_NAME
    if target.exists():
        print(f"{target} existe déjà, rien à faire.")
        return target

    api = KaggleApi()
    api.authenticate()
    print(f"Téléchargement de {FILE_NAME} depuis {KAGGLE_DATASET} ...")
    api.dataset_download_file(KAGGLE_DATASET, FILE_NAME, path=str(out_dir))

    # Kaggle renvoie parfois le fichier zippé
    zipped = out_dir / f"{FILE_NAME}.zip"
    if zipped.exists():
        with zipfile.ZipFile(zipped) as zf:
            zf.extractall(out_dir)
        zipped.unlink()
    print(f"OK : {target}")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="data/raw")
    args = parser.parse_args()
    download(resolve(args.out_dir))


if __name__ == "__main__":
    main()
