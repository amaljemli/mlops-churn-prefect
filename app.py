"""
app.py
Service REST FastAPI exposant la fonction predict() (et retrain())
du modèle de prédiction du churn entraîné et sauvegardé sur disque.

Démarrage :
    uvicorn app:app --reload --host 0.0.0.0 --port 8000
Documentation Swagger :
    http://127.0.0.1:8000/docs
"""

import logging
import os
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from model_pipeline import (
    evaluate_model,
    load_model,
    predict_churn,
    prepare_data,
    save_model,
    train_model,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MODEL_PATH = os.getenv("MODEL_PATH", "churn_model.joblib")
SCALER_PATH = os.getenv("SCALER_PATH", "scaler.joblib")
METADATA_PATH = os.getenv("METADATA_PATH", "model_metadata.joblib")
DATA_PATH = os.getenv("DATA_PATH", "Churn_Modelling.csv")

app = FastAPI(
    title="Churn Prediction API",
    description=(
        "API REST FastAPI exposant le modèle ML de prédiction du churn client "
        "(Atelier 4 MLOps)."
    ),
    version="1.0.0",
)

model = None
scaler = None
metadata = None


def _load_artifacts():
    """Charge le modèle, le scaler et les métadonnées depuis le disque."""
    global model, scaler, metadata
    if not (
        os.path.exists(MODEL_PATH)
        and os.path.exists(SCALER_PATH)
        and os.path.exists(METADATA_PATH)
    ):
        logger.warning(
            "Artefacts introuvables (%s, %s, %s). Entraînez d'abord le modèle.",
            MODEL_PATH,
            SCALER_PATH,
            METADATA_PATH,
        )
        return
    model, scaler, metadata = load_model(MODEL_PATH, SCALER_PATH, METADATA_PATH)
    logger.info("Modèle chargé depuis %s", MODEL_PATH)


_load_artifacts()


class ClientFeatures(BaseModel):
    """Caractéristiques d'un client bancaire pour la prédiction de churn."""

    CreditScore: int = Field(
        ..., ge=300, le=900, description="Score de crédit du client"
    )
    Gender: Literal["Male", "Female"] = Field(..., description="Genre du client")
    Age: int = Field(..., ge=18, le=120, description="Âge du client")
    Tenure: int = Field(..., ge=0, le=50, description="Ancienneté en années")
    Balance: float = Field(..., ge=0.0, description="Solde du compte")
    NumOfProducts: int = Field(
        ..., ge=1, le=10, description="Nombre de produits bancaires"
    )
    HasCrCard: int = Field(
        ..., ge=0, le=1, description="Possède une carte de crédit (0 ou 1)"
    )
    IsActiveMember: int = Field(..., ge=0, le=1, description="Membre actif (0 ou 1)")
    EstimatedSalary: float = Field(..., ge=0.0, description="Salaire annuel estimé")
    Geography: Literal["France", "Germany", "Spain"] = Field(..., description="Pays")

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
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
        }
    )


class RetrainRequest(BaseModel):
    """Paramètres optionnels pour le réentraînement du modèle (/retrain)."""

    data_path: str = Field(
        default=DATA_PATH, description="Chemin vers le CSV d'entraînement"
    )
    test_size: float = Field(
        default=0.2, gt=0.05, lt=0.5, description="Proportion du jeu de test"
    )
    random_state: int = Field(default=42, description="Graine aléatoire")
    tune: bool = Field(default=False, description="Activer RandomizedSearchCV")


@app.get("/", tags=["health"])
def root():
    """Vérifie l'état de l'API et du modèle chargé."""
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "model_path": MODEL_PATH,
        "docs_url": "/docs",
    }


@app.post("/predict", tags=["prediction"])
def predict(features: ClientFeatures):
    """
    Effectue une prédiction de churn en fonction des caractéristiques fournies.

    Args:
        features (ClientFeatures): Caractéristiques du client.

    Returns:
        dict: Prédiction binaire (0=Reste, 1=Churn), libellé et probabilité de churn.

    Raises:
        HTTPException: Si le modèle n'est pas chargé ou si une erreur survient.
    """
    if model is None or scaler is None or metadata is None:
        _load_artifacts()
    if model is None or scaler is None or metadata is None:
        raise HTTPException(
            status_code=503,
            detail=(
                f"Modèle introuvable à l'emplacement '{MODEL_PATH}'. "
                "Veuillez entraîner le modèle d'abord."
            ),
        )

    try:
        pred, proba = predict_churn(
            features.model_dump(),
            model,
            scaler,
            metadata["columns"],
            metadata["num_cols"],
        )
        label = "Churn" if pred == 1 else "Reste"
        return {
            "prediction": int(pred),
            "label": label,
            "churn_probability": round(float(proba), 4),
        }
    except Exception as exc:
        logger.exception("Erreur lors de la prédiction")
        raise HTTPException(
            status_code=500, detail=f"Erreur lors de la prédiction : {exc}"
        ) from exc


@app.post("/retrain", tags=["training"])
def retrain(params: RetrainRequest):
    """
    Réentraîne le modèle avec les paramètres fournis, sauvegarde les nouveaux
    artefacts sur disque et recharge le modèle en mémoire.
    """
    if not os.path.exists(params.data_path):
        raise HTTPException(
            status_code=404,
            detail=f"Fichier de données introuvable : '{params.data_path}'",
        )

    try:
        X_train, X_test, y_train, y_test, new_scaler, columns = prepare_data(
            params.data_path,
            test_size=params.test_size,
            random_state=params.random_state,
        )
        new_model, best_model_name = train_model(
            X_train,
            y_train,
            tune=params.tune,
            random_state=params.random_state,
        )
        metrics = evaluate_model(new_model, X_test, y_test)
        save_model(
            new_model,
            new_scaler,
            columns,
            model_path=MODEL_PATH,
            scaler_path=SCALER_PATH,
            metadata_path=METADATA_PATH,
        )
        _load_artifacts()
        return {
            "status": "retrained",
            "best_model": best_model_name,
            "metrics": {k: round(float(v), 4) for k, v in metrics.items()},
        }
    except Exception as exc:
        logger.exception("Erreur lors du réentraînement")
        raise HTTPException(
            status_code=500, detail=f"Erreur lors du réentraînement : {exc}"
        ) from exc
