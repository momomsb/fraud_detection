# Détection de fraude à l'ouverture de compte : chaîne MLOps

Projet du module MLOps : un modèle qui détecte les demandes d'ouverture de compte
bancaire frauduleuses, avec toute la chaîne MLOps autour (données versionnées,
pipeline reproductible, suivi des expériences, API, conteneur, CI/CD, monitoring).

## Données : Bank Account Fraud (BAF), Feedzai, NeurIPS 2022

- environ 1 million de demandes réparties sur 8 mois (colonne `month`, de 0 à 7) ;
- 30 variables anonymisées et bruitées (revenu, âge, ancienneté, vélocité des demandes, appareil, etc.) ;
- cible `fraud_bool`, environ **1,1 % de fraude** (classe très déséquilibrée) ;
- les valeurs manquantes sont codées par des nombres négatifs (`-1`) ;
- le dataset a été conçu pour étudier l'**équité** : il contient des attributs sensibles (âge, revenu, statut d'emploi).

Source : [Kaggle, sgpjesus/bank-account-fraud-dataset-neurips-2022](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022). On utilise `Base.csv`.

## Architecture

```mermaid
flowchart LR
    K[Kaggle<br/>Base.csv] -->|dvc add| D[(Remote DVC)]
    subgraph Pipeline DVC
      V[validate] --> S[split<br/>temporel] --> T[train<br/>LightGBM] --> E[evaluate] --> DR[drift]
    end
    D --> V
    T -->|params, métriques,<br/>modèle| M[(MLflow<br/>tracking + registry)]
    T --> A[models/model.joblib]
    A --> API[API FastAPI<br/>Docker]
    API -->|/metrics| P[Prometheus] --> G[Grafana]
    API -->|logs JSONL| DR
    GH[GitHub Actions] -->|tests, dvc repro,<br/>docker build| API
    GH -->|tag v*| R[ghcr.io]
```

| Étape MLOps | Outil | Fichiers |
|---|---|---|
| Versioning du code | Git + GitHub | |
| Versioning des données et modèles | DVC | `dvc.yaml`, `params.yaml` |
| Validation des données | contrôles de schéma maison | `src/fraud_detection/data/validate.py` |
| Entraînement | scikit-learn + LightGBM | `src/fraud_detection/train.py` |
| Suivi des expériences, registry | MLflow | `mlflow.db`, `mlruns/` |
| Évaluation (performance + équité) | sklearn | `src/fraud_detection/evaluate.py` |
| Service du modèle | FastAPI + Pydantic | `api/` |
| Conteneurisation | Docker, docker compose | `Dockerfile`, `docker-compose.yml` |
| CI/CD | GitHub Actions, GHCR | `.github/workflows/` |
| Monitoring technique | Prometheus + Grafana | `configs/` |
| Monitoring de dérive | PSI (Population Stability Index) | `src/fraud_detection/monitoring/drift.py` |

## Choix de modélisation

- **Découpage temporel** : entraînement sur les mois 0 à 4, validation sur le mois 5, test sur les mois 6 et 7.
  Un découpage aléatoire surestimerait les performances, puisqu'en production on prédit toujours le futur.
- **Métrique principale : TPR à 5 % de FPR**, la métrique du papier BAF. Elle traduit une contrainte métier :
  la banque accepte d'envoyer en vérification au plus 5 % des clients légitimes. On suit aussi la ROC AUC et
  la PR AUC. L'accuracy ne veut rien dire ici : prédire « jamais fraude » donnerait 99 %.
- **Seuil de décision** fixé sur la validation, puis contrôlé sur le test : on vérifie que le FPR réel reste proche de 5 %.
- **Équité** : rapport des FPR entre les clients de 50 ans et plus et les autres (*predictive equality*).
  Une valeur de 1 signifie que les deux groupes sont traités de la même façon.
- **LightGBM** : rapide sur 1 million de lignes, gère nativement les manquants, et `scale_pos_weight` compense le déséquilibre.
- Le **prétraitement fait partie du pipeline sauvegardé** : l'API applique exactement les mêmes transformations qu'à l'entraînement.

## Démarrage

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt
pip install -e .
```

### 1. Récupérer les données

Il faut s'authentifier auprès de Kaggle une fois : `kaggle auth login` (connexion dans le navigateur), ou un token
généré sur https://www.kaggle.com/settings/api et placé dans la variable `KAGGLE_API_TOKEN`.

```powershell
python -m fraud_detection.data.download   # télécharge data/raw/Base.csv
dvc add data/raw/Base.csv                 # versionne les données (crée Base.csv.dvc)
git add data/raw/Base.csv.dvc data/raw/.gitignore
```

Pour tester la chaîne en quelques secondes sans Kaggle, on peut générer des données synthétiques au même format :

```powershell
python -m fraud_detection.data.synthetic --rows 50000 --out data/raw/Base.csv
```

### 2. Lancer le pipeline

```powershell
dvc repro            # validate -> split -> train -> evaluate -> drift
dvc metrics show     # métriques de validation et de test
dvc plots show       # courbes ROC et précision-rappel (HTML)
```

Pour comparer des expériences, modifiez `params.yaml` (par ex. `num_leaves`, `scale_pos_weight`), puis :

```powershell
dvc exp run -S model.params.num_leaves=63
dvc exp show
```

### 3. Consulter les expériences dans MLflow

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db   # http://localhost:5000
```

Chaque run contient les paramètres, les métriques de validation et de test, l'importance des variables et le
modèle enregistré dans le registry sous le nom `baf-fraud-lgbm`.

### 4. Servir le modèle

```powershell
uvicorn api.main:app --reload       # http://localhost:8000/docs
```

| Méthode | Route | Rôle |
|---|---|---|
| GET | `/health` | état du service |
| GET | `/model-info` | version, seuil, métriques du modèle servi |
| POST | `/predict` | score d'une demande, avec la décision `accept` ou `review` |
| POST | `/predict/batch` | jusqu'à 1000 demandes |
| GET | `/metrics` | métriques Prometheus |

### 5. Stack complète avec Docker

```powershell
docker compose up -d --build
```

- API : http://localhost:8000/docs
- MLflow : http://localhost:5000 (pour y envoyer les runs : `$env:MLFLOW_TRACKING_URI="http://localhost:5000"` avant `dvc repro`)
- Prometheus : http://localhost:9090
- Grafana : http://localhost:3000 (admin / admin), tableau de bord « API fraude - production »

### 6. Monitoring de dérive

```powershell
# train (mois 0 à 4) contre test (mois 6 et 7) : simulation de la production
python -m fraud_detection.monitoring.drift
# contre les requêtes réellement reçues par l'API
python -m fraud_detection.monitoring.drift --current logs/predictions.jsonl --fail-on-alert
```

Le rapport `reports/drift_report.html` donne le PSI de chaque variable et du score du modèle
(< 0,1 stable, 0,1 à 0,25 à surveiller, > 0,25 dérive). Avec `--fail-on-alert`, le script renvoie le code 1
en cas de dérive, ce qui peut déclencher un réentraînement.

### 7. Tests

```powershell
pytest -q
ruff check src api tests
```

## Stratégie de branches (Git Flow)

```mermaid
gitGraph
    commit id: "socle du projet"
    branch develop
    checkout develop
    branch feature/data
    commit id: "données"
    checkout develop
    merge feature/data
    branch feature/model
    commit id: "modèle"
    checkout develop
    merge feature/model
    branch release/0.1.0
    commit id: "version 0.1.0"
    checkout main
    merge release/0.1.0 tag: "v0.1.0"
    checkout develop
    merge release/0.1.0
```

| Branche | Rôle | Créée depuis | Fusionnée dans |
|---|---|---|---|
| `main` | code en production : chaque commit correspond à une version taguée (`vX.Y.Z`) | | |
| `develop` | intégration : toutes les fonctionnalités terminées s'y retrouvent | `main` | `release/*` |
| `feature/<nom>` | une fonctionnalité (ex. `feature/api`, `feature/drift-monitoring`) | `develop` | `develop` |
| `release/<version>` | préparation d'une version : derniers correctifs, numéro de version | `develop` | `main` et `develop` |
| `hotfix/<nom>` | correctif urgent en production | `main` | `main` et `develop` |
| `experiment/<nom>` | essai de modélisation (hyperparamètres, autre algorithme), suivi par MLflow et DVC | `develop` | `develop` si l'essai est concluant |

Règles :
- on ne pousse jamais directement sur `main` ni sur `develop` : tout passe par une pull request, et la CI doit être verte avant la fusion ;
- les fusions se font sans fast-forward (`--no-ff`), pour que chaque fonctionnalité reste visible dans l'historique ;
- les messages de commit suivent les [Conventional Commits](https://www.conventionalcommits.org/fr/) : `feat:`, `fix:`, `test:`, `ci:`, `docs:`, `chore:`.

Travail quotidien sur une fonctionnalité :

```powershell
git switch develop
git pull
git switch -c feature/ma-fonctionnalite
# ... modifications, commits ...
git push -u origin feature/ma-fonctionnalite
# puis ouvrir une pull request vers develop sur GitHub
```

## Mise en place sur GitHub

1. **Protection des branches** (Settings > Branches > Add rule) pour `main` et `develop` : imposer une pull request
   avant fusion, et le succès des jobs `test`, `pipeline` et `docker` de la CI. `main` reste la branche par défaut :
   à l'ouverture d'une pull request de fonctionnalité, choisir `develop` comme branche de base.
2. **CI** (`.github/workflows/ci.yml`) : à chaque push et à chaque pull request, la CI lance le lint et les tests,
   exécute le pipeline DVC complet sur des données synthétiques, construit l'image Docker et teste l'API.
3. **Remote DVC** : GitHub ne stocke pas des fichiers de cette taille. Les données et les modèles vont dans un
   stockage compatible S3, ici un bucket privé [Backblaze B2](https://www.backblaze.com/cloud-storage) (10 Go gratuits).
   Les mêmes commandes marchent avec Cloudflare R2, MinIO ou AWS S3 : seul l'endpoint change.
   ```powershell
   dvc remote add -d storage s3://<bucket>/dvc
   dvc remote modify storage endpointurl https://s3.<region>.backblazeb2.com
   dvc remote modify storage region <region>
   # clés : --local les écrit dans .dvc/config.local, jamais commité
   dvc remote modify --local storage access_key_id <keyID>
   dvc remote modify --local storage secret_access_key <applicationKey>
   dvc push
   ```
4. **CD** (`.github/workflows/release.yml`) : ajoutez les secrets `DVC_ACCESS_KEY_ID` et `DVC_SECRET_ACCESS_KEY`,
   puis créez un tag (`git tag v0.2.0 && git push origin v0.2.0`). Le workflow récupère le vrai modèle avec `dvc pull` et
   publie l'image sur `ghcr.io/<utilisateur>/<depot>`.

## Structure

```
├── api/                      API FastAPI (main.py, schemas.py)
├── configs/                  Prometheus et Grafana
├── data/raw/                 Base.csv (suivi par DVC)
├── models/                   model.joblib + metadata.json (sorties DVC)
├── reports/                  métriques, courbes, rapport de dérive
├── src/fraud_detection/
│   ├── data/                 download, synthetic, validate, split
│   ├── monitoring/drift.py   PSI
│   ├── features.py           prétraitement (pipeline sklearn)
│   ├── metrics.py            TPR à FPR fixé, équité
│   ├── train.py              LightGBM + MLflow
│   └── evaluate.py           évaluation sur le test
├── tests/                    tests unitaires et tests de l'API
├── dvc.yaml / params.yaml    pipeline et hyperparamètres
├── Dockerfile / docker-compose.yml
└── .github/workflows/        CI et release
```

## Pistes d'amélioration

- Comparer plusieurs modèles (régression logistique, XGBoost) et optimiser les hyperparamètres avec Optuna, chaque essai étant journalisé dans MLflow.
- Atténuer les biais : seuils par groupe d'âge, ou retirer les attributs sensibles et mesurer l'effet sur le TPR et l'équité.
- Tester la robustesse sur les variantes I à V du dataset BAF, qui contiennent des biais contrôlés.
- Explicabilité avec SHAP dans la réponse de l'API.
- Workflow GitHub planifié (cron) qui lance le monitoring de dérive et ouvre une issue en cas d'alerte.
