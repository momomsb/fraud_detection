# Journal des versions

Format inspiré de [Keep a Changelog](https://keepachangelog.com/fr/1.1.0/), versions selon [SemVer](https://semver.org/lang/fr/).
## [0.2.0] - 2026-12-17

### Ajouté
- Remote DVC sur un bucket S3 Backblaze B2 : données (`Base.csv`) et modèles versionnés hors de git.
- Premier modèle entraîné sur le vrai dataset BAF (1 million de demandes).
- La CD récupère le modèle avec `dvc pull` et publie l'image sur GHCR à chaque tag.

### Corrigé
- Early stopping de LightGBM basé uniquement sur l'AUC : l'entraînement s'arrêtait à tort au 2e arbre.
  TPR à 5 % de FPR sur les mois de test : 0,405 avant, 0,535 après.

### Constaté
- Biais selon l'âge : les clients de 50 ans et plus sont environ 3 fois plus souvent faussement signalés (rapport des FPR : 0,32).
- Dérive des variables `velocity_*` et `zip_count_4w` entre l'entraînement et le test, sans dérive du score du modèle.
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
