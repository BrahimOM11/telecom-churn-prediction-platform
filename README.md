# telecom-churn-prediction-platform

Plateforme de prédiction du churn client (taux d'attrition) pour le secteur des télécoms, conçue avec une architecture MLOps complète : validation qualité des données, entraînement reproductible suivi avec MLflow, surveillance de dérive statistique, API FastAPI temps réel/batch, tests automatisés, conteneurisation Docker et intégration continue GitHub Actions.

## Contexte et enjeux métier

Dans le secteur télécom, le coût d'acquisition d'un nouvel abonné est nettement supérieur au coût de rétention d'un client existant. L'objectif de cette plateforme est de :

- identifier en amont les abonnés présentant un risque de résiliation ;
- quantifier ce risque sous forme de probabilité exploitable (`0–100 %`) ;
- associer chaque niveau de risque (`Faible`, `Modéré`, `Critique`) à une action de rétention opérationnelle ;
- garantir la fiabilité du modèle dans le temps via des contrôles de qualité et de dérive statistique.

## Architecture technique

```text
+-----------------------+     +------------------------+     +-----------------------+
|  src/generate_data.py | --> |  src/validate_data.py  | --> |      src/train.py     |
|  5 000 profils        |     |  Schéma, unicité,      |     |  StandardScaler +     |
|  clients télécom      |     |  complétude, règles    |     |  OneHotEncoder +      |
|  (data/raw/)          |     |  métier                |     |  RandomForest         |
+-----------------------+     +------------------------+     +----+-------------+----+
                                                                  |             |
                                                                  v             v
                                                        +---------------+  +---------+
                                                        | MLflow store  |  | models/ |
                                                        | (mlruns/)     |  | joblib  |
                                                        +---------------+  +----+----+
                                                                                |
           +--------------------------------------------------------------------+
           v
+-----------------------+     +-------------------------+     +----------------------+
|  src/drift_monitor.py |     |       src/api.py        |     |   tests/ + CI/CD     |
|  Test KS (p < 0.05)   |     |  FastAPI (lifespan)     |     |   pytest +           |
|  data/reports/        |     |  - GET  /health         |     |   GitHub Actions +   |
|  drift_report.json    |     |  - POST /predict        |     |   Docker Compose     |
+-----------------------+     |  - POST /predict-batch  |     +----------------------+
                              +-------------------------+
```

## Stack et bonnes pratiques MLOps

- **Données & ML** : `pandas`, `numpy`, `scikit-learn`, `scipy`, `joblib`
- **Tracking d'expériences** : `MLflow` (paramètres, métriques et artefact modèle)
- **Serving API** : `FastAPI`, `Pydantic` v2, `uvicorn` (préchargement via `lifespan`, code HTTP `503` si modèle absent)
- **Qualité logicielle** : typage statique (`type hints`), `pathlib.Path`, journalisation structurée `logging`, configuration centralisée (`src/config.py`)
- **Validation & CI** : `pytest` (tests unitaires et d'intégration), GitHub Actions (`.github/workflows/ci.yml`)
- **Conteneurisation** : `Dockerfile` slim et `docker-compose.yml` (API + serveur MLflow)

## Structure du projet

```text
telecom-churn-prediction-platform/
├── .github/workflows/ci.yml
├── data/
│   ├── raw/
│   └── reports/
├── models/
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── generate_data.py
│   ├── validate_data.py
│   ├── train.py
│   ├── drift_monitor.py
│   └── api.py
├── tests/
│   ├── __init__.py
│   ├── test_validation.py
│   └── test_api.py
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .gitignore
└── README.md
```

## Guide de lancement

### Exécution en local

```bash
# 1. Cloner le dépôt
git clone https://github.com/BrahimOM11/telecom-churn-prediction-platform.git
cd telecom-churn-prediction-platform

# 2. Créer et activer un environnement virtuel
python -m venv venv
# Windows (PowerShell) :
venv\Scripts\Activate.ps1
# Linux / macOS :
# source venv/bin/activate

# 3. Installer les dépendances
pip install -r requirements.txt

# 4. Exécuter le pipeline complet
python src/generate_data.py
python src/validate_data.py
python src/train.py
python src/drift_monitor.py

# 5. Lancer les tests
pytest -v

# 6. Démarrer l'API de scoring
uvicorn src.api:app --reload
```

Pour consulter l'interface MLflow en local :

```bash
mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db --port 5000
```

### Exécution via Docker Compose

```bash
docker compose up --build
```

- API FastAPI : `http://127.0.0.1:8000` (Swagger : `/docs`)
- Interface MLflow : `http://127.0.0.1:5000`

## Exemples d'appels API

### Vérification de santé

```bash
curl http://127.0.0.1:8000/health
```

### Scoring unitaire (`POST /predict`)

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "customer_id": "TEL-900001",
    "tenure_months": 2,
    "contract_type": "Mensuel",
    "monthly_charges_mad": 480.0,
    "total_charges_mad": 960.0,
    "support_tickets_3m": 6,
    "data_usage_gb": 18.0,
    "payment_method": "Espèces / Agence"
  }'
```

**Réponse observée :**

```json
{
  "customer_id": "TEL-900001",
  "churn_risk": 1,
  "churn_probability_pct": 89.73,
  "risk_tier": "Critique",
  "retention_action": "Contacter sous 24 h avec une offre de fidélisation personnalisée (remise ou migration contrat annuel)."
}
```

### Scoring batch (`POST /predict-batch`)

```bash
curl -X POST "http://127.0.0.1:8000/predict-batch" \
  -H "Content-Type: application/json" \
  -d '{
    "customers": [
      {
        "customer_id": "TEL-900001",
        "tenure_months": 2,
        "contract_type": "Mensuel",
        "monthly_charges_mad": 480.0,
        "total_charges_mad": 960.0,
        "support_tickets_3m": 6,
        "data_usage_gb": 18.0,
        "payment_method": "Espèces / Agence"
      }
    ]
  }'
```

## Résultats du modèle

Métriques enregistrées dans MLflow (`run_id` : `856d052506f842289f5ec245772e86b8`) et exportées dans `data/reports/training_metrics.json` (`4 000` lignes d'entraînement, `1 000` lignes de test stratifié, taux de churn global : `24.62 %`, `random_state = 42`) :

| Métrique | Score |
| :--- | ---: |
| **Accuracy** | `0.7530` |
| **Precision** | `0.4987` |
| **Recall** | `0.7967` |
| **F1-score** | `0.6135` |
| **ROC-AUC** | `0.8491` |

Le choix `class_weight="balanced"` privilégie volontairement le **Recall** (`0.7967`) afin de détecter près de 8 clients sur 10 sur le point de résilier.

### Surveillance de dérive statistique (`data/reports/drift_report.json`)

Test de Kolmogorov-Smirnov (`alpha = 0.05`) entre le jeu de référence (`5 000` lignes) et un batch récent simulé (`800` lignes) :

| Variable | Statistique KS | p-value | Dérive détectée |
| :--- | ---: | ---: | :---: |
| `tenure_months` | `0.01670` | `0.988946` | Non |
| `monthly_charges_mad` | `0.07470` | `0.000858` | **Oui** |
| `total_charges_mad` | `0.02945` | `0.577343` | Non |
| `support_tickets_3m` | `0.06235` | `0.008970` | **Oui** |
| `data_usage_gb` | `0.02435` | `0.798446` | Non |

Suite des tests automatisés (`pytest -v`) : **10/10 tests réussis**.

## Auteur

**Brahim Omrani**  
Élève ingénieur en Management des Systèmes d'Information — ESITH Casablanca

- GitHub : [https://github.com/BrahimOM11/telecom-churn-prediction-platform](https://github.com/BrahimOM11/telecom-churn-prediction-platform)
- LinkedIn : [https://www.linkedin.com/in/omrani-brahim](https://www.linkedin.com/in/omrani-brahim)
