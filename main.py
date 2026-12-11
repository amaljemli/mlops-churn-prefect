"""
main.py
Point d'entrée CLI pour exécuter le pipeline de modélisation du churn :
préparation des données, entraînement, évaluation, sauvegarde/chargement
du modèle et prédiction sur un nouveau client.

Exemples d'utilisation :
    python main.py --action train --data Churn_Modelling.csv
    python main.py --action evaluate --data Churn_Modelling.csv
    python main.py --action predict
"""

import argparse

import mlflow

from model_pipeline import (
    configure_mlflow,
    evaluate_model,
    load_model,
    predict_churn,
    prepare_data,
    save_model,
    train_model,
)

DEFAULT_CLIENT = {
    "CreditScore": 850,
    "Gender": "Male",
    "Age": 43,
    "Tenure": 2,
    "Balance": 125510.82,
    "NumOfProducts": 1,
    "HasCrCard": 1,
    "IsActiveMember": 1,
    "EstimatedSalary": 79084.10,
    "Geography": "Spain",
}


def run_prepare(data_path="Churn_Modelling.csv"):
    """Prépare les données train/test à partir du fichier CSV."""
    return prepare_data(data_path)


def run_train_only(X_train, y_train, tune=True):
    """Entraîne et retourne le meilleur modèle."""
    return train_model(X_train, y_train, tune=tune)


def run_save(
    model,
    scaler,
    columns,
    model_path="churn_model.joblib",
    scaler_path="scaler.joblib",
    metadata_path="model_metadata.joblib",
):
    """Sauvegarde le modèle, le scaler et les métadonnées."""
    save_model(
        model,
        scaler,
        columns,
        model_path=model_path,
        scaler_path=scaler_path,
        metadata_path=metadata_path,
    )


def run_load(
    model_path="churn_model.joblib",
    scaler_path="scaler.joblib",
    metadata_path="model_metadata.joblib",
):
    """Charge le modèle, le scaler et les métadonnées sauvegardés."""
    return load_model(model_path, scaler_path, metadata_path)


def run_evaluate_only(model, X_test, y_test):
    """Évalue un modèle sur le jeu de test."""
    return evaluate_model(model, X_test, y_test)


def run_predict_only(model, scaler, metadata, client_dict=None):
    """Exécute une prédiction pour un client donné (ou l'exemple par défaut)."""
    client = client_dict or DEFAULT_CLIENT
    pred, proba = predict_churn(
        client, model, scaler, metadata["columns"], metadata["num_cols"]
    )
    label = "Churn" if pred else "Reste"
    print(f"Prédiction: {label} (probabilité de churn = {proba:.2%})")
    return pred, float(proba)


def run_train(args):
    configure_mlflow()
    X_train, X_test, y_train, y_test, scaler, columns = run_prepare(args.data)
    with mlflow.start_run(run_name="cli_train_pipeline"):
        model, best_model_name = run_train_only(X_train, y_train, tune=not args.no_tune)
        print(f"Modèle sélectionné : {best_model_name}")
        run_evaluate_only(model, X_test, y_test)
        run_save(
            model,
            scaler,
            columns,
            model_path=args.model_path,
            scaler_path=args.scaler_path,
            metadata_path=args.metadata_path,
        )


def run_evaluate(args):
    _, X_test, _, y_test, _, _ = run_prepare(args.data)
    model, _, _ = run_load(args.model_path, args.scaler_path, args.metadata_path)
    run_evaluate_only(model, X_test, y_test)


def run_predict(args):
    model, scaler, metadata = run_load(
        args.model_path, args.scaler_path, args.metadata_path
    )
    run_predict_only(model, scaler, metadata)


def main():
    parser = argparse.ArgumentParser(
        description="Pipeline ML modulaire - Churn Modeling"
    )
    parser.add_argument(
        "--action",
        type=str,
        choices=["train", "evaluate", "predict"],
        default="train",
        help="Action à exécuter : train, evaluate ou predict",
    )
    parser.add_argument(
        "--data",
        type=str,
        default="Churn_Modelling.csv",
        help="Chemin du fichier CSV",
    )
    parser.add_argument("--model_path", type=str, default="churn_model.joblib")
    parser.add_argument("--scaler_path", type=str, default="scaler.joblib")
    parser.add_argument("--metadata_path", type=str, default="model_metadata.joblib")
    parser.add_argument(
        "--no-tune",
        dest="no_tune",
        action="store_true",
        help="Désactive l'optimisation des hyperparamètres (plus rapide)",
    )

    args = parser.parse_args()

    if args.action == "train":
        run_train(args)
    elif args.action == "evaluate":
        run_evaluate(args)
    elif args.action == "predict":
        run_predict(args)


if __name__ == "__main__":
    main()
