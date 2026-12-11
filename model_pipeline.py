"""
model_pipeline.py
Modularisation du notebook Churn_Modeling_Ameliore.ipynb en fonctions
réutilisables pour le pipeline ML (préparation, entraînement, évaluation,
sauvegarde, chargement, prédiction) avec suivi d'expériences MLflow (Atelier 5).
"""

import os

import joblib
import matplotlib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Configuration MLflow (backend SQLite local par défaut - Étape 03 Atelier 5)
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
MLFLOW_EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "Churn_Modeling_MLOps")

# Colonnes numériques à standardiser (identique au notebook)
NUM_COLS = [
    "CreditScore",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "EstimatedSalary",
]

# Grilles d'hyperparamètres pour le tuning (identique au notebook)
PARAM_GRIDS = {
    "Random Forest": {
        "n_estimators": [100, 200, 300, 400],
        "max_depth": [4, 6, 8, 10, None],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
    },
    "Gradient Boosting": {
        "n_estimators": [100, 200, 300],
        "learning_rate": [0.01, 0.05, 0.1, 0.2],
        "max_depth": [2, 3, 4, 5],
        "subsample": [0.7, 0.85, 1.0],
    },
    "XGBoost": {
        "n_estimators": [100, 200, 300],
        "learning_rate": [0.01, 0.05, 0.1, 0.2],
        "max_depth": [3, 4, 5, 6],
        "subsample": [0.7, 0.85, 1.0],
        "colsample_bytree": [0.7, 0.85, 1.0],
    },
    "Logistic Regression": {
        "C": [0.01, 0.1, 1, 10, 100],
    },
}


def configure_mlflow(tracking_uri=None, experiment_name=None):
    """Configure l'URI de suivi MLflow (SQLite/local) et l'expérience active."""
    uri = tracking_uri or os.getenv("MLFLOW_TRACKING_URI", MLFLOW_TRACKING_URI)
    exp_name = experiment_name or os.getenv(
        "MLFLOW_EXPERIMENT_NAME", MLFLOW_EXPERIMENT_NAME
    )
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(exp_name)
    return uri, exp_name


def _log_training_to_mlflow(
    best_model,
    best_model_name,
    cv_scores,
    X_train,
    tune,
    n_iter,
    random_state,
    best_params=None,
    best_cv_score=None,
):
    """Enregistre les paramètres, métriques CV et le modèle dans le run MLflow actif."""
    mlflow.log_param("best_model_name", best_model_name)
    mlflow.log_param("tune", tune)
    mlflow.log_param("n_iter", n_iter)
    mlflow.log_param("random_state", random_state)
    mlflow.log_param("n_train_samples", len(X_train))
    mlflow.log_param("n_features", X_train.shape[1])

    if best_params:
        for param_name, param_value in best_params.items():
            mlflow.log_param(f"tuned_{param_name}", param_value)
    else:
        model_params = best_model.get_params()
        for key in ("n_estimators", "max_depth", "learning_rate", "C"):
            if key in model_params:
                mlflow.log_param(f"model_{key}", model_params[key])

    for name, score in cv_scores.items():
        safe_name = name.lower().replace(" ", "_")
        mlflow.log_metric(f"cv_roc_auc_{safe_name}", float(score))

    final_cv = (
        float(best_cv_score)
        if best_cv_score is not None
        else float(cv_scores[best_model_name])
    )
    mlflow.log_metric("best_cv_roc_auc", final_cv)

    input_example = X_train.iloc[:5] if hasattr(X_train, "iloc") else None
    mlflow.sklearn.log_model(
        sk_model=best_model,
        name="model",
        input_example=input_example,
        serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
    )


def prepare_data(filepath, test_size=0.2, random_state=42):
    """
    Charge le fichier CSV, nettoie et encode les variables, puis découpe
    en train/test et standardise les colonnes numériques.

    Args:
        filepath (str): chemin vers le fichier Churn_Modelling.csv
        test_size (float): proportion du jeu de test
        random_state (int): graine aléatoire pour la reproductibilité

    Returns:
        X_train_scaled, X_test_scaled, y_train, y_test, scaler, columns
    """
    df = pd.read_csv(filepath)

    # Suppression des identifiants sans valeur prédictive
    df_model = df.drop(columns=["RowNumber", "CustomerId", "Surname"])

    # Encodage de Gender en binaire explicite
    df_model["Gender"] = df_model["Gender"].map({"Male": 1, "Female": 0})

    # One-hot encoding de Geography (on garde l'information, pas de suppression)
    df_model = pd.get_dummies(df_model, columns=["Geography"], drop_first=True)

    X = df_model.drop(columns=["Exited"])
    y = df_model["Exited"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # Scaling appris uniquement sur le train (évite la fuite de données)
    scaler = StandardScaler()
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    X_train_scaled[NUM_COLS] = scaler.fit_transform(X_train[NUM_COLS])
    X_test_scaled[NUM_COLS] = scaler.transform(X_test[NUM_COLS])

    columns = list(X_train_scaled.columns)

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, columns


def train_model(
    X_train, y_train, tune=True, n_iter=25, random_state=42, log_mlflow=True
):
    """
    Entraîne et compare 4 modèles (Logistic Regression, Random Forest,
    Gradient Boosting, XGBoost), sélectionne le meilleur selon le ROC-AUC,
    optimise ses hyperparamètres si tune=True, et enregistre les paramètres,
    métriques et le modèle dans MLflow.

    Returns:
        best_model, best_model_name
    """
    models = {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=random_state
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=random_state
        ),
        "Gradient Boosting": GradientBoostingClassifier(random_state=random_state),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            eval_metric="logloss",
            scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
            random_state=random_state,
        ),
    }

    # Comparaison rapide des modèles via validation croisée stratifiée
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    for model in models.values():
        model.fit(X_train, y_train)

    # Sélection du meilleur modèle selon un score ROC-AUC en CV
    cv_scores = {
        name: cross_val_score(model, X_train, y_train, scoring="roc_auc", cv=cv).mean()
        for name, model in models.items()
    }
    best_model_name = max(cv_scores, key=cv_scores.get)
    print("Meilleur modèle avant tuning :", best_model_name)
    print("Scores ROC-AUC (CV) :", cv_scores)

    base_model = models[best_model_name]
    best_model = base_model
    best_params = None
    best_cv_score = None

    if tune:
        search = RandomizedSearchCV(
            base_model,
            PARAM_GRIDS[best_model_name],
            n_iter=n_iter,
            scoring="roc_auc",
            cv=cv,
            random_state=random_state,
            n_jobs=-1,
        )
        search.fit(X_train, y_train)
        print("Meilleurs paramètres :", search.best_params_)
        print("Meilleur score CV (ROC-AUC) :", round(search.best_score_, 4))
        best_model = search.best_estimator_
        best_params = search.best_params_
        best_cv_score = search.best_score_

    if log_mlflow:
        configure_mlflow()
        if mlflow.active_run() is not None:
            _log_training_to_mlflow(
                best_model,
                best_model_name,
                cv_scores,
                X_train,
                tune,
                n_iter,
                random_state,
                best_params=best_params,
                best_cv_score=best_cv_score,
            )
        else:
            run_name = f"train_{best_model_name.replace(' ', '_')}"
            with mlflow.start_run(run_name=run_name):
                _log_training_to_mlflow(
                    best_model,
                    best_model_name,
                    cv_scores,
                    X_train,
                    tune,
                    n_iter,
                    random_state,
                    best_params=best_params,
                    best_cv_score=best_cv_score,
                )

    return best_model, best_model_name


def _log_evaluation_to_mlflow(metrics, cm_path, report_path):
    """Enregistre les métriques de test et les artefacts dans le run MLflow actif."""
    for key, value in metrics.items():
        mlflow.log_metric(key, float(value))
    mlflow.log_artifact(cm_path, artifact_path="evaluation")
    mlflow.log_artifact(report_path, artifact_path="evaluation")


def evaluate_model(model, X_test, y_test, log_mlflow=True, artifacts_dir="artifacts"):
    """
    Évalue les performances du modèle sur le jeu de test, génère les artefacts
    d'évaluation (matrice de confusion PNG + rapport texte) et les enregistre
    dans MLflow (métriques + artefacts).

    Returns:
        dict contenant les métriques calculées
    """
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred, zero_division=0),
        "f1": f1_score(y_test, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, proba),
    }

    report_text = classification_report(
        y_test, pred, target_names=["Reste", "Churn"], zero_division=0
    )
    cm = confusion_matrix(y_test, pred)

    print("=== Performance du modèle sur le jeu de test ===")
    for key, value in metrics.items():
        print(f"{key.capitalize():10s}: {round(value, 4)}")
    print()
    print(report_text)
    print("Matrice de confusion :")
    print(cm)

    if log_mlflow:
        os.makedirs(artifacts_dir, exist_ok=True)
        cm_path = os.path.join(artifacts_dir, "confusion_matrix.png")
        report_path = os.path.join(artifacts_dir, "classification_report.txt")

        disp = ConfusionMatrixDisplay(
            confusion_matrix=cm, display_labels=["Reste", "Churn"]
        )
        fig, ax = plt.subplots(figsize=(5, 4))
        disp.plot(ax=ax, cmap="Blues", colorbar=False)
        ax.set_title("Matrice de confusion - Churn Modeling")
        fig.tight_layout()
        fig.savefig(cm_path)
        plt.close(fig)

        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report_text)

        configure_mlflow()
        if mlflow.active_run() is not None:
            _log_evaluation_to_mlflow(metrics, cm_path, report_path)
        else:
            with mlflow.start_run(run_name="evaluate_model"):
                _log_evaluation_to_mlflow(metrics, cm_path, report_path)

    return metrics


def save_model(
    model,
    scaler,
    columns,
    model_path="churn_model.joblib",
    scaler_path="scaler.joblib",
    metadata_path="model_metadata.joblib",
):
    """
    Sauvegarde le modèle entraîné, le scaler et les métadonnées
    (colonnes attendues, colonnes numériques) sur disque et comme artefacts MLflow
    si un run est actif.
    """
    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)
    joblib.dump({"columns": columns, "num_cols": NUM_COLS}, metadata_path)
    print(f"Modèle sauvegardé : {model_path}")
    print(f"Scaler sauvegardé : {scaler_path}")
    print(f"Métadonnées sauvegardées : {metadata_path}")

    if mlflow.active_run() is not None:
        mlflow.log_artifact(model_path, artifact_path="joblib_artifacts")
        mlflow.log_artifact(scaler_path, artifact_path="joblib_artifacts")
        mlflow.log_artifact(metadata_path, artifact_path="joblib_artifacts")


def load_model(
    model_path="churn_model.joblib",
    scaler_path="scaler.joblib",
    metadata_path="model_metadata.joblib",
):
    """
    Charge le modèle, le scaler et les métadonnées sauvegardés.

    Returns:
        model, scaler, metadata (dict avec 'columns' et 'num_cols')
    """
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    metadata = joblib.load(metadata_path)
    print(f"Modèle chargé depuis {model_path}")
    return model, scaler, metadata


def predict_churn(client_dict, model, scaler, columns, num_cols):
    """
    Prédit si un client va résilier (churn) à partir de ses caractéristiques.

    Returns:
        pred (int): 0 = reste, 1 = churn
        proba (float): probabilité de churn
    """
    row = pd.DataFrame([client_dict])
    row["Gender"] = row["Gender"].map({"Male": 1, "Female": 0})
    row = pd.get_dummies(row, columns=["Geography"])

    for col in columns:
        if col not in row.columns:
            row[col] = 0
    row = row[columns]

    row[num_cols] = scaler.transform(row[num_cols])
    proba = model.predict_proba(row)[0, 1]
    pred = int(proba >= 0.5)
    return pred, proba
