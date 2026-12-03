# MLOps — Pipeline Churn Modeling avec Prefect

Projet MLOps (Esprit — UP ASI) combinant l'installation de l'environnement Ubuntu/Python (**Atelier 1**), la modularisation du pipeline de prédiction du churn client (**Atelier 2**) et l'orchestration, le contrôle qualité/sécurité, les tests unitaires, la planification quotidienne et la synchronisation Git avec **Prefect** (**Atelier 3**).

---

## Structure du projet

```text
ml_project/
├── Churn_Modelling.csv       # Jeu de données Churn Modeling
├── model_pipeline.py         # Fonctions ML (préparation, entraînement, évaluation, sauvegarde, prédiction)
├── main.py                   # Point d'entrée CLI et fonctions appelées par les tasks Prefect
├── pipeline_prefect.py       # Tâches (@task) et flows (@flow) Prefect
├── deploiement_prefect.py    # Déploiement et planification quotidienne (cron)
├── tests/
│   └── test_pipeline.py      # Tests unitaires (pytest)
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
black model_pipeline.py main.py pipeline_prefect.py
flake8 --max-line-length=100 model_pipeline.py main.py pipeline_prefect.py
bandit -ll model_pipeline.py main.py pipeline_prefect.py
pytest -v
```
