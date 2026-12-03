"""
model_pipeline.py
Modularisation du notebook Churn_Modeling_Ameliore.ipynb en fonctions
réutilisables pour le pipeline ML (préparation, entraînement, évaluation,
sauvegarde et chargement du modèle).
"""

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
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


def train_model(X_train, y_train, tune=True, n_iter=25, random_state=42):
    """
    Entraîne et compare 4 modèles (Logistic Regression, Random Forest,
    Gradient Boosting, XGBoost), sélectionne le meilleur selon le ROC-AUC
    (sur un split de validation interne), puis optimise ses hyperparamètres
    avec RandomizedSearchCV si tune=True.

    Args:
        X_train: features d'entraînement (déjà standardisées)
        y_train: cible d'entraînement
        tune (bool): active l'optimisation des hyperparamètres
        n_iter (int): nombre d'itérations pour RandomizedSearchCV
        random_state (int): graine aléatoire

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
        return search.best_estimator_, best_model_name

    return base_model, best_model_name


def evaluate_model(model, X_test, y_test):
    """
    Évalue les performances du modèle sur le jeu de test et affiche
    les métriques principales (accuracy, precision, recall, F1, ROC-AUC)
    ainsi que la matrice de confusion.

    Args:
        model: modèle entraîné
        X_test: features de test
        y_test: cible de test

    Returns:
        dict contenant les métriques calculées
    """
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred),
        "recall": recall_score(y_test, pred),
        "f1": f1_score(y_test, pred),
        "roc_auc": roc_auc_score(y_test, proba),
    }

    print("=== Performance du modèle sur le jeu de test ===")
    for key, value in metrics.items():
        print(f"{key.capitalize():10s}: {round(value, 4)}")
    print()
    print(classification_report(y_test, pred, target_names=["Reste", "Churn"]))
    print("Matrice de confusion :")
    print(confusion_matrix(y_test, pred))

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
    (colonnes attendues, colonnes numériques) nécessaires pour
    appliquer le même pipeline sur de nouvelles données.
    """
    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)
    joblib.dump({"columns": columns, "num_cols": NUM_COLS}, metadata_path)
    print(f"Modèle sauvegardé : {model_path}")
    print(f"Scaler sauvegardé : {scaler_path}")
    print(f"Métadonnées sauvegardées : {metadata_path}")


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

    Args:
        client_dict (dict): doit contenir CreditScore, Gender, Age, Tenure,
            Balance, NumOfProducts, HasCrCard, IsActiveMember,
            EstimatedSalary, Geography (France/Germany/Spain)
        model: modèle entraîné
        scaler: scaler entraîné sur le train
        columns (list): colonnes attendues par le modèle, dans l'ordre
        num_cols (list): colonnes numériques à standardiser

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
