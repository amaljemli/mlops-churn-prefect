"""
pipeline_prefect.py
Orchestration complète du pipeline MLOps (Churn Modeling) avec Prefect :
- Récupération/synchronisation Git (Étape 06)
- Installation des dépendances
- Formatage (black), Qualité (flake8), Sécurité (bandit), Tests unitaires (pytest)
- Préparation des données, Entraînement, Sauvegarde, Chargement, Évaluation, Prédiction
"""

import argparse
import os
import shutil
import subprocess  # nosec B404
import sys
import time
import urllib.error
import urllib.request

import mlflow
from prefect import flow, get_run_logger, task

import main as ml_main
from model_pipeline import configure_mlflow

# Fichiers ciblés uniquement pour les étapes de qualité et sécurité (RQ Atelier 3)
TARGET_FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py", "app.py"]
DEFAULT_DATA_PATH = "Churn_Modelling.csv"
DEFAULT_MODEL_PATH = "churn_model.joblib"
DEFAULT_SCALER_PATH = "scaler.joblib"
DEFAULT_METADATA_PATH = "model_metadata.joblib"
DEFAULT_API_HOST = "0.0.0.0"  # nosec B104
DEFAULT_API_PORT = 8000
DEFAULT_MLFLOW_PORT = 5000
DEFAULT_MLFLOW_BACKEND = "sqlite:///mlflow.db"


def _run_command(cmd):
    """Exécute une commande système de façon sécurisée (sans shell=True)."""
    result = subprocess.run(  # nosec B603
        cmd,
        check=False,
        capture_output=True,
        text=True,
    )
    return result


# ---------------------------------------------------------------------------
# Étape 06 : Tâche Git (récupération du projet depuis un dépôt distant)
# ---------------------------------------------------------------------------
@task(name="git-pull-project")
def git_pull_project(repo_url: str = "", target_dir: str = "."):
    """Récupère ou met à jour le projet depuis un dépôt Git distant."""
    logger = get_run_logger()
    git_dir = os.path.join(target_dir, ".git")

    if os.path.isdir(git_dir):
        remote_check = _run_command(["git", "-C", target_dir, "remote"])
        if remote_check.stdout.strip():
            logger.info("Synchronisation du dépôt Git (git pull)...")
            res = _run_command(["git", "-C", target_dir, "pull", "--ff-only"])
            if res.stdout:
                logger.info(res.stdout.strip())
            if res.returncode != 0:
                logger.warning("git pull avertissement : %s", res.stderr.strip())
            return "pulled"
        logger.info("Dépôt Git local initialisé (aucun remote configuré).")
        return "local_only"

    if repo_url:
        logger.info("Clonage du dépôt Git %s dans %s...", repo_url, target_dir)
        res = _run_command(["git", "clone", repo_url, target_dir])
        if res.returncode != 0:
            raise RuntimeError(f"Échec git clone : {res.stderr}")
        return "cloned"

    logger.info("Aucun dépôt Git configuré ; poursuite avec les fichiers locaux.")
    return "skipped"


# ---------------------------------------------------------------------------
# Étape 02.1 (1) : Installation des dépendances
# ---------------------------------------------------------------------------
@task(name="install-dependencies")
def install_dependencies(requirements_file: str = "requirements.txt"):
    """Installe les dépendances Python depuis requirements.txt."""
    logger = get_run_logger()
    logger.info("Installation des dépendances depuis %s...", requirements_file)
    res = _run_command(
        [sys.executable, "-m", "pip", "install", "-r", requirements_file]
    )
    if res.returncode != 0:
        logger.error(res.stderr)
        raise RuntimeError(f"pip install a échoué : {res.stderr}")
    logger.info("Dépendances installées avec succès.")
    return True


# ---------------------------------------------------------------------------
# Étape 04 : Formatage, Qualité, Sécurité et Tests unitaires
# ---------------------------------------------------------------------------
@task(name="format-code")
def format_code():
    """Formate uniquement les fichiers du projet avec black."""
    logger = get_run_logger()
    logger.info("Formatage du code avec black sur %s...", TARGET_FILES)
    res = _run_command([sys.executable, "-m", "black", *TARGET_FILES])
    if res.stdout:
        logger.info(res.stdout.strip())
    if res.stderr:
        logger.info(res.stderr.strip())
    if res.returncode != 0:
        raise RuntimeError(f"Échec du formatage black : {res.stderr}")
    return True


@task(name="check-code-quality")
def check_code_quality():
    """Vérifie la qualité du code avec flake8 uniquement sur TARGET_FILES."""
    logger = get_run_logger()
    logger.info("Vérification de la qualité (flake8) sur %s...", TARGET_FILES)
    res = _run_command(
        [
            sys.executable,
            "-m",
            "flake8",
            "--max-line-length=100",
            *TARGET_FILES,
        ]
    )
    if res.stdout:
        logger.info(res.stdout.strip())
    if res.returncode != 0:
        raise RuntimeError(f"Problèmes de qualité détectés :\n{res.stdout}{res.stderr}")
    logger.info("Qualité du code validée (0 erreur flake8).")
    return True


@task(name="check-code-security")
def check_code_security():
    """Analyse la sécurité du code avec bandit uniquement sur TARGET_FILES."""
    logger = get_run_logger()
    logger.info("Analyse de sécurité (bandit) sur %s...", TARGET_FILES)
    res = _run_command([sys.executable, "-m", "bandit", "-ll", *TARGET_FILES])
    if res.stdout:
        logger.info(res.stdout.strip())
    if res.returncode != 0:
        raise RuntimeError(
            f"Vulnérabilités détectées par bandit :\n{res.stdout}{res.stderr}"
        )
    logger.info("Analyse de sécurité bandit validée.")
    return True


@task(name="run-unit-tests")
def run_unit_tests(test_path: str = "tests/test_pipeline.py"):
    """Exécute les tests unitaires avec pytest."""
    logger = get_run_logger()
    logger.info("Exécution des tests unitaires (%s)...", test_path)
    res = _run_command([sys.executable, "-m", "pytest", "-v", test_path])
    if res.stdout:
        logger.info(res.stdout.strip())
    if res.returncode != 0:
        raise RuntimeError(f"Échec des tests unitaires :\n{res.stdout}{res.stderr}")
    logger.info("Tous les tests unitaires ont réussi.")
    return True


# ---------------------------------------------------------------------------
# Étape 02.1 (2 à 6) + Prédiction : Tâches ML appelant main.py
# ---------------------------------------------------------------------------
@task(name="prepare-data")
def prepare_data_task(data_path: str = DEFAULT_DATA_PATH):
    """Prépare les données en appelant main.run_prepare."""
    logger = get_run_logger()
    logger.info("Préparation des données depuis %s...", data_path)
    X_train, X_test, y_train, y_test, scaler, columns = ml_main.run_prepare(data_path)
    logger.info(
        "Données préparées : %d lignes train, %d lignes test, %d features.",
        len(X_train),
        len(X_test),
        len(columns),
    )
    return X_train, X_test, y_train, y_test, scaler, columns


@task(name="train-model")
def train_model_task(X_train, y_train, tune: bool = False):
    """Entraîne le modèle en appelant main.run_train_only."""
    logger = get_run_logger()
    logger.info("Entraînement du modèle (tune=%s)...", tune)
    model, best_model_name = ml_main.run_train_only(X_train, y_train, tune=tune)
    logger.info("Meilleur modèle entraîné : %s", best_model_name)
    return model, best_model_name


@task(name="save-model")
def save_model_task(
    model,
    scaler,
    columns,
    model_path: str = DEFAULT_MODEL_PATH,
    scaler_path: str = DEFAULT_SCALER_PATH,
    metadata_path: str = DEFAULT_METADATA_PATH,
):
    """Sauvegarde le modèle en appelant main.run_save."""
    logger = get_run_logger()
    ml_main.run_save(
        model,
        scaler,
        columns,
        model_path=model_path,
        scaler_path=scaler_path,
        metadata_path=metadata_path,
    )
    logger.info("Modèle et artefacts sauvegardés dans %s.", model_path)
    return model_path


@task(name="load-model")
def load_model_task(
    model_path: str = DEFAULT_MODEL_PATH,
    scaler_path: str = DEFAULT_SCALER_PATH,
    metadata_path: str = DEFAULT_METADATA_PATH,
):
    """Charge le modèle en appelant main.run_load."""
    logger = get_run_logger()
    model, scaler, metadata = ml_main.run_load(
        model_path=model_path,
        scaler_path=scaler_path,
        metadata_path=metadata_path,
    )
    logger.info("Modèle chargé avec succès depuis %s.", model_path)
    return model, scaler, metadata


@task(name="evaluate-model")
def evaluate_model_task(model, X_test, y_test):
    """Évalue le modèle en appelant main.run_evaluate_only."""
    logger = get_run_logger()
    metrics = ml_main.run_evaluate_only(model, X_test, y_test)
    logger.info(
        "Évaluation terminée : accuracy=%.4f, f1=%.4f, roc_auc=%.4f",
        metrics["accuracy"],
        metrics["f1"],
        metrics["roc_auc"],
    )
    return metrics


@task(name="predict-churn")
def predict_task(model, scaler, metadata, client_dict=None):
    """Réalise une prédiction en appelant main.run_predict_only."""
    logger = get_run_logger()
    pred, proba = ml_main.run_predict_only(
        model, scaler, metadata, client_dict=client_dict
    )
    label = "Churn" if pred else "Reste"
    logger.info("Résultat prédiction : %s (probabilité = %.2f%%)", label, proba * 100)
    return {"prediction": label, "probability": proba}


@task(name="clean-artifacts")
def clean_artifacts_task():
    """Supprime les dossiers de cache temporaires (__pycache__, .pytest_cache)."""
    logger = get_run_logger()
    removed = []
    for folder in ["__pycache__", ".pytest_cache", "tests/__pycache__"]:
        if os.path.isdir(folder):
            shutil.rmtree(folder)
            removed.append(folder)
    logger.info("Nettoyage terminé. Dossiers supprimés : %s", removed)
    return removed


@task(name="start-fastapi")
def start_api_task(
    host: str = DEFAULT_API_HOST,
    port: int = DEFAULT_API_PORT,
    background: bool = True,
):
    """Démarre l'API REST FastAPI (app:app) avec Uvicorn (Atelier 4)."""
    logger = get_run_logger()
    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "app:app",
        "--host",
        host,
        "--port",
        str(port),
    ]
    if not background:
        logger.info(
            "Lancement de FastAPI au premier plan sur http://%s:%d ...", host, port
        )
        cmd.append("--reload")
        res = subprocess.run(cmd, check=False)  # nosec B603
        if res.returncode != 0:
            raise RuntimeError(f"Uvicorn s'est arrêté avec le code {res.returncode}")
        return f"http://{host}:{port}/docs"

    # Arrête une éventuelle instance précédente sur le même port
    subprocess.run(  # nosec B603 B607
        ["pkill", "-f", f"uvicorn app:app.*--port {port}"],
        check=False,
        capture_output=True,
    )
    time.sleep(1)

    logger.info(
        "Lancement de FastAPI en arrière-plan sur http://%s:%d (log: uvicorn.log)...",
        host,
        port,
    )
    with open("uvicorn.log", "w", encoding="utf-8") as log_file:
        subprocess.Popen(  # nosec B603
            cmd,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )

    health_url = f"http://127.0.0.1:{port}/docs"
    for _ in range(20):
        try:
            with urllib.request.urlopen(health_url, timeout=2) as resp:  # nosec B310
                if resp.status == 200:
                    logger.info("API FastAPI prête : %s", health_url)
                    return health_url
        except (urllib.error.URLError, OSError):
            time.sleep(1)

    raise RuntimeError(f"L'API FastAPI n'a pas répondu sur {health_url}")


@task(name="start-mlflow-ui")
def start_mlflow_ui_task(
    host: str = DEFAULT_API_HOST,
    port: int = DEFAULT_MLFLOW_PORT,
    backend_store_uri: str = DEFAULT_MLFLOW_BACKEND,
    background: bool = True,
):
    """Démarre l'interface web MLflow avec backend SQLite (Atelier 5)."""
    logger = get_run_logger()
    cmd = [
        sys.executable,
        "-m",
        "mlflow",
        "ui",
        "--backend-store-uri",
        backend_store_uri,
        "--host",
        host,
        "--port",
        str(port),
        "--workers",
        "1",
        "--allowed-hosts",
        "*",
        "--cors-allowed-origins",
        "*",
    ]
    mlflow_env = os.environ.copy()
    mlflow_env["MLFLOW_SERVER_ENABLE_JOB_EXECUTION"] = "false"

    if not background:
        logger.info(
            "Lancement de MLflow UI au premier plan sur http://%s:%d ...", host, port
        )
        res = subprocess.run(cmd, check=False, env=mlflow_env)  # nosec B603
        if res.returncode != 0:
            raise RuntimeError(f"MLflow UI s'est arrêté avec le code {res.returncode}")
        return f"http://{host}:{port}"

    subprocess.run(  # nosec B603 B607
        ["pkill", "-f", f"mlflow.*--port {port}"],
        check=False,
        capture_output=True,
    )
    time.sleep(1)

    logger.info(
        "Lancement de MLflow UI en arrière-plan (backend=%s, log=mlflow_ui.log)...",
        backend_store_uri,
    )
    with open("mlflow_ui.log", "w", encoding="utf-8") as log_file:
        subprocess.Popen(  # nosec B603
            cmd,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            env=mlflow_env,
            start_new_session=True,
        )

    health_url = f"http://127.0.0.1:{port}"
    for _ in range(60):
        try:
            with urllib.request.urlopen(health_url, timeout=2) as resp:  # nosec B310
                if resp.status == 200:
                    logger.info("Interface MLflow prête : %s", health_url)
                    return health_url
        except (urllib.error.URLError, OSError):
            time.sleep(1)

    raise RuntimeError(f"MLflow UI n'a pas répondu sur {health_url}")


# ---------------------------------------------------------------------------
# Définition des Flows Prefect (Étapes 02.2, 04, 05, 06)
# ---------------------------------------------------------------------------
@flow(name="install")
def install(requirements_file: str = "requirements.txt"):
    """Flow d'installation des dépendances."""
    return install_dependencies(requirements_file)


@flow(name="code")
def code():
    """Flow de suivi du code : formatage, qualité, sécurité et tests unitaires."""
    format_code()
    check_code_quality()
    check_code_security()
    run_unit_tests()
    return "code_checks_passed"


@flow(name="train")
def train(
    data_path: str = DEFAULT_DATA_PATH,
    tune: bool = False,
    model_path: str = DEFAULT_MODEL_PATH,
    scaler_path: str = DEFAULT_SCALER_PATH,
    metadata_path: str = DEFAULT_METADATA_PATH,
):
    """Flow de préparation des données, d'entraînement et de sauvegarde du modèle."""
    X_train, _, y_train, _, scaler, columns = prepare_data_task(data_path)
    model, best_model_name = train_model_task(X_train, y_train, tune=tune)
    save_model_task(
        model,
        scaler,
        columns,
        model_path=model_path,
        scaler_path=scaler_path,
        metadata_path=metadata_path,
    )
    return best_model_name


@flow(name="evaluate")
def evaluate(
    data_path: str = DEFAULT_DATA_PATH,
    model_path: str = DEFAULT_MODEL_PATH,
    scaler_path: str = DEFAULT_SCALER_PATH,
    metadata_path: str = DEFAULT_METADATA_PATH,
):
    """Flow de chargement du modèle sauvegardé et d'évaluation sur le jeu de test."""
    _, X_test, _, y_test, _, _ = prepare_data_task(data_path)
    model, _, _ = load_model_task(
        model_path=model_path,
        scaler_path=scaler_path,
        metadata_path=metadata_path,
    )
    metrics = evaluate_model_task(model, X_test, y_test)
    return metrics


@flow(name="predict")
def predict(
    model_path: str = DEFAULT_MODEL_PATH,
    scaler_path: str = DEFAULT_SCALER_PATH,
    metadata_path: str = DEFAULT_METADATA_PATH,
):
    """Flow de chargement du modèle et prédiction sur un exemple client."""
    model, scaler, metadata = load_model_task(
        model_path=model_path,
        scaler_path=scaler_path,
        metadata_path=metadata_path,
    )
    return predict_task(model, scaler, metadata)


@flow(name="clean")
def clean():
    """Flow de maintenance pour nettoyer les caches temporaires."""
    return clean_artifacts_task()


@flow(name="api")
def api(
    host: str = DEFAULT_API_HOST,
    port: int = DEFAULT_API_PORT,
    background: bool = True,
):
    """Flow permettant le démarrage du service REST FastAPI (Atelier 4)."""
    return start_api_task(host=host, port=port, background=background)


@flow(name="mlflow")
def mlflow_ui(
    host: str = DEFAULT_API_HOST,
    port: int = DEFAULT_MLFLOW_PORT,
    backend_store_uri: str = DEFAULT_MLFLOW_BACKEND,
    background: bool = True,
):
    """Flow permettant le démarrage automatisé de l'interface MLflow (Atelier 5)."""
    return start_mlflow_ui_task(
        host=host,
        port=port,
        backend_store_uri=backend_store_uri,
        background=background,
    )


@flow(name="all")
def all_flow(
    data_path: str = DEFAULT_DATA_PATH,
    tune: bool = False,
    run_git_sync: bool = True,
):
    """
    Flow complet :
    Git sync -> Suivi du code (formatage, qualité, sécurité, tests)
    -> Préparation -> Entraînement -> Sauvegarde -> Chargement -> Évaluation -> Prédiction
    avec suivi complet MLflow (paramètres, métriques, modèle, artefacts).
    """
    if run_git_sync:
        git_pull_project()

    code()

    configure_mlflow()
    run_label = "prefect_all_tuned" if tune else "prefect_all_baseline"
    with mlflow.start_run(run_name=run_label):
        X_train, X_test, y_train, y_test, scaler, columns = prepare_data_task(data_path)
        model, best_model_name = train_model_task(X_train, y_train, tune=tune)
        save_model_task(model, scaler, columns)
        loaded_model, loaded_scaler, metadata = load_model_task()
        metrics = evaluate_model_task(loaded_model, X_test, y_test)
        prediction = predict_task(loaded_model, loaded_scaler, metadata)

    return {
        "best_model": best_model_name,
        "metrics": metrics,
        "prediction": prediction,
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description="Pipeline MLOps orchestré avec Prefect"
    )
    parser.add_argument(
        "--flow",
        type=str,
        required=True,
        choices=[
            "all",
            "train",
            "entrainement",
            "evaluate",
            "predict",
            "code",
            "install",
            "clean",
            "api",
            "mlflow",
        ],
        help="Nom du flow Prefect à exécuter",
    )
    parser.add_argument(
        "--data",
        type=str,
        default=DEFAULT_DATA_PATH,
        help="Chemin du dataset CSV",
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        help="Active le tuning RandomizedSearchCV lors de l'entraînement",
    )
    parser.add_argument(
        "--foreground",
        action="store_true",
        help="Exécute le serveur au premier plan (pour --flow api ou --flow mlflow)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = parse_args()

    if cli_args.flow == "all":
        all_flow(data_path=cli_args.data, tune=cli_args.tune)
    elif cli_args.flow in ("train", "entrainement"):
        train(data_path=cli_args.data, tune=cli_args.tune)
    elif cli_args.flow == "evaluate":
        evaluate(data_path=cli_args.data)
    elif cli_args.flow == "predict":
        predict()
    elif cli_args.flow == "code":
        code()
    elif cli_args.flow == "install":
        install()
    elif cli_args.flow == "clean":
        clean()
    elif cli_args.flow == "api":
        api(background=not cli_args.foreground)
    elif cli_args.flow == "mlflow":
        mlflow_ui(background=not cli_args.foreground)
