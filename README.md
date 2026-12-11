# MLOps — Pipeline Churn Modeling avec Prefect

Projet MLOps (Esprit — UP ASI) combinant l'installation de l'environnement Ubuntu/Python (**Atelier 1**), la modularisation du pipeline de prédiction du churn client (**Atelier 2**) et l'orchestration, le contrôle qualité/sécurité, les tests unitaires, la planification quotidienne et la synchronisation Git avec **Prefect** (**Atelier 3**).

---

## Structure du projet

```text
ml_project/
├── Churn_Modelling.csv       # Jeu de données Churn Modeling
├── model_pipeline.py         # Fonctions ML (préparation, entraînement, évaluation, sauvegarde, prédiction)
├── main.py                   # Point d'entrée CLI et fonctions appelées par les tasks Prefect
├── app.py                    # API REST FastAPI (/predict, /retrain, /docs) - Atelier 4
├── pipeline_prefect.py       # Tâches (@task) et flows (@flow) Prefect (incluant --flow api)
├── deploiement_prefect.py    # Déploiement et planification quotidienne (cron)
├── tests/
│   └── test_pipeline.py      # Tests unitaires ML + FastAPI (pytest)
├── test_environment.py       # Script de vérification d'environnement (Atelier 1)
├── requirements.txt          # Dépendances Python
├── pytest.ini                # Configuration pytest
└── .gitignore
```

---

## 1. Installation de l'environnement (Atelier 1 & Étape 01)

```bash
mkdir -p ~/ml_project && cd ~/ml_project
virtualenv venv
source venv/bin/activate
pip install -r requirements.txt
python test_environment.py
```

---

## 2. Exécution des flows Prefect en ligne de commande (Étapes 02, 03 & 04)

```bash
# Flow complet : Git pull -> Code (black, flake8, bandit, pytest) -> Data -> Train -> Save -> Load -> Evaluate -> Predict
python pipeline_prefect.py --flow all

# Flows individuels
python pipeline_prefect.py --flow code
python pipeline_prefect.py --flow entrainement
python pipeline_prefect.py --flow evaluate
python pipeline_prefect.py --flow predict
python pipeline_prefect.py --flow install
python pipeline_prefect.py --flow clean
```

> Les vérifications de formatage (`black`), qualité (`flake8`) et sécurité (`bandit`) ciblent uniquement `model_pipeline.py`, `main.py` et `pipeline_prefect.py`.

---

## 3. Automatisation, planification et déploiement Prefect (Étape 05)

### Terminal 1 — Serveur Prefect & Interface Web (`:4200`)
```bash
source venv/bin/activate
prefect server start --host 0.0.0.0
```
Interface disponible sur `http://localhost:4200` (ou `http://<IP_VM>:4200`).

### Terminal 2 — Worker & enregistrement des déploiements planifiés
```bash
source venv/bin/activate
prefect config set PREFECT_API_URL="http://127.0.0.1:4200/api"
python deploiement_prefect.py
```

### Terminal 3 — Liste et déclenchement manuel des déploiements
```bash
source venv/bin/activate
prefect deployment ls
prefect deployment run 'all/ml-pipeline-all'
prefect deployment run 'train/ml-pipeline-train'
```

---

## 4. Tests unitaires & Qualité du code

```bash
black model_pipeline.py main.py pipeline_prefect.py app.py
flake8 --max-line-length=100 model_pipeline.py main.py pipeline_prefect.py app.py
bandit -ll model_pipeline.py main.py pipeline_prefect.py app.py
pytest -v
```

---

## 5. Exposition de l'API REST avec FastAPI (Atelier 4)

### Démarrage direct via Uvicorn
```bash
source venv/bin/activate
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```
Ou en arrière-plan :
```bash
nohup uvicorn app:app --reload --host 0.0.0.0 --port 8000 > uvicorn.log 2>&1 &
```

### Démarrage via Prefect
```bash
python pipeline_prefect.py --flow api
```

### Documentation interactive Swagger & test `POST /predict`
- Swagger UI : `http://127.0.0.1:8000/docs` (ou `http://<IP_VM>:8000/docs`)
- Exemple de requête `curl` sur `POST /predict` :
```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "CreditScore": 850,
    "Gender": "Male",
    "Age": 43,
    "Tenure": 2,
    "Balance": 125510.82,
    "NumOfProducts": 1,
    "HasCrCard": 1,
    "IsActiveMember": 1,
    "EstimatedSalary": 79084.10,
    "Geography": "Spain"
  }'
```
- Endpoint bonus `POST /retrain` également exposé pour réentraîner le modèle à la demande.

---

## 6. Suivi des expériences et gestion des modèles avec MLflow (Atelier 5)

### Démarrer l'interface MLflow (backend SQLite)

#### Option A — Commande automatisée via Prefect (recommandé)
```bash
python pipeline_prefect.py --flow mlflow
```

#### Option B — Commande directe MLflow UI
```bash
source venv/bin/activate
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 0.0.0.0 --port 5000 --allowed-hosts "*" &
```

Interface disponible sur : `http://127.0.0.1:5000` (ou `http://<IP_VM>:5000`).

### Ce qui est enregistré automatiquement dans MLflow (`model_pipeline.py`)
- **Paramètres (`mlflow.log_param`)** : modèle sélectionné, hyperparamètres (`n_estimators`, `max_depth`, `learning_rate`, `tune`, `random_state`, taille du dataset).
- **Métriques (`mlflow.log_metric`)** : scores ROC-AUC en validation croisée des 4 modèles candidats + métriques sur le jeu de test (`accuracy`, `precision`, `recall`, `f1`, `roc_auc`).
- **Modèles (`mlflow.sklearn.log_model`)** : modèle entraîné avec exemple d'entrée (`input_example`) et signature.
- **Artefacts (`mlflow.log_artifact`)** : `evaluation/confusion_matrix.png`, `evaluation/classification_report.txt` et `joblib_artifacts/*.joblib`.

### Lancer des expériences comparables dans MLflow
```bash
python pipeline_prefect.py --flow all
python pipeline_prefect.py --flow all --tune
```
