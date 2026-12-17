# Journal des versions

Format inspiré de [Keep a Changelog](https://keepachangelog.com/fr/1.1.0/), versions selon [SemVer](https://semver.org/lang/fr/).

## [0.1.0] - 2026-12-17

Première version de la chaîne MLOps complète.

### Ajouté
- Données : téléchargement de `Base.csv` (BAF) depuis Kaggle, validation du schéma, découpage temporel (mois 0 à 4 / 5 / 6 et 7), générateur de données synthétiques pour les tests.
- Modèle : pipeline scikit-learn + LightGBM, seuil de décision fixé à 5 % de faux positifs, suivi des expériences et Model Registry avec MLflow.
- Évaluation : ROC AUC, PR AUC, TPR à 5 % de FPR, équité par groupe d'âge (rapport des FPR), métriques par mois.
- Monitoring : détection de dérive par PSI (variables et score du modèle), rapport HTML.
- Pipeline DVC reproductible : `validate`, `split`, `train`, `evaluate`, `drift`.
- API FastAPI : `/predict`, `/predict/batch`, `/model-info`, `/health`, métriques Prometheus, journal des prédictions.
- Docker et docker compose (API, MLflow, Prometheus, Grafana).
- CI GitHub Actions (lint, tests, pipeline sur données synthétiques, build Docker) et publication de l'image sur GHCR à chaque tag.
