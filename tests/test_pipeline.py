"""
tests/test_pipeline.py
Tests unitaires pour le pipeline ML de prédiction du churn.
"""

import os
import pandas as pd
import pytest

from main import DEFAULT_CLIENT
from model_pipeline import (
    NUM_COLS,
    evaluate_model,
    load_model,
    predict_churn,
    prepare_data,
    save_model,
)
from sklearn.linear_model import LogisticRegression


@pytest.fixture
def sample_csv(tmp_path):
    """Crée un petit jeu de données synthétique au format Churn_Modelling.csv."""
    rows = []
    geographies = ["France", "Germany", "Spain"]
    genders = ["Male", "Female"]
    for i in range(40):
        rows.append(
            {
                "RowNumber": i + 1,
                "CustomerId": 15600000 + i,
                "Surname": f"User{i}",
                "CreditScore": 600 + (i % 10) * 20,
                "Geography": geographies[i % 3],
                "Gender": genders[i % 2],
                "Age": 25 + (i % 30),
                "Tenure": i % 10,
                "Balance": 50000.0 + i * 1000.0,
                "NumOfProducts": 1 + (i % 3),
                "HasCrCard": i % 2,
                "IsActiveMember": (i + 1) % 2,
                "EstimatedSalary": 40000.0 + i * 500.0,
                "Exited": 1 if i % 4 == 0 else 0,
            }
        )
    csv_path = tmp_path / "sample_churn.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    return str(csv_path)


def test_prepare_data_shapes_and_columns(sample_csv):
    X_train, X_test, y_train, y_test, scaler, columns = prepare_data(
        sample_csv, test_size=0.25, random_state=42
    )
    assert len(X_train) == 30
    assert len(X_test) == 10
    assert len(y_train) == 30
    assert len(y_test) == 10
    assert "RowNumber" not in columns
    assert "CustomerId" not in columns
    assert "Surname" not in columns
    assert set(NUM_COLS).issubset(set(columns))
    assert scaler is not None


def test_save_load_evaluate_and_predict(sample_csv, tmp_path):
    X_train, X_test, y_train, y_test, scaler, columns = prepare_data(
        sample_csv, test_size=0.25, random_state=42
    )
    model = LogisticRegression(max_iter=500, random_state=42)
    model.fit(X_train, y_train)

    model_path = str(tmp_path / "model.joblib")
    scaler_path = str(tmp_path / "scaler.joblib")
    meta_path = str(tmp_path / "meta.joblib")

    save_model(
        model,
        scaler,
        columns,
        model_path=model_path,
        scaler_path=scaler_path,
        metadata_path=meta_path,
    )
    assert os.path.exists(model_path)
    assert os.path.exists(scaler_path)
    assert os.path.exists(meta_path)

    loaded_model, loaded_scaler, metadata = load_model(
        model_path=model_path,
        scaler_path=scaler_path,
        metadata_path=meta_path,
    )
    metrics = evaluate_model(loaded_model, X_test, y_test, log_mlflow=False)
    assert "roc_auc" in metrics
    assert 0.0 <= metrics["accuracy"] <= 1.0

    pred, proba = predict_churn(
        DEFAULT_CLIENT,
        loaded_model,
        loaded_scaler,
        metadata["columns"],
        metadata["num_cols"],
    )
    assert pred in (0, 1)
    assert 0.0 <= proba <= 1.0


def test_fastapi_predict_endpoint(sample_csv, tmp_path, monkeypatch):
    """Vérifie le point de terminaison POST /predict et la gestion d'erreur."""
    from fastapi.testclient import TestClient

    import app as api_module

    X_train, _, y_train, _, scaler, columns = prepare_data(
        sample_csv, test_size=0.25, random_state=42
    )
    model = LogisticRegression(max_iter=500, random_state=42)
    model.fit(X_train, y_train)

    model_path = str(tmp_path / "model.joblib")
    scaler_path = str(tmp_path / "scaler.joblib")
    meta_path = str(tmp_path / "meta.joblib")
    save_model(model, scaler, columns, model_path, scaler_path, meta_path)

    monkeypatch.setattr(api_module, "MODEL_PATH", model_path)
    monkeypatch.setattr(api_module, "SCALER_PATH", scaler_path)
    monkeypatch.setattr(api_module, "METADATA_PATH", meta_path)
    api_module._load_artifacts()

    client = TestClient(api_module.app)

    health_resp = client.get("/")
    assert health_resp.status_code == 200
    assert health_resp.json()["model_loaded"] is True

    resp = client.post("/predict", json=DEFAULT_CLIENT)
    assert resp.status_code == 200
    body = resp.json()
    assert body["prediction"] in (0, 1)
    assert body["label"] in ("Churn", "Reste")
    assert 0.0 <= body["churn_probability"] <= 1.0

    bad_resp = client.post("/predict", json={"CreditScore": 100})
    assert bad_resp.status_code == 422


def test_mlflow_tracking_logging(sample_csv, tmp_path, monkeypatch):
    """Vérifie le suivi MLflow (paramètres, métriques, modèle et artefacts)."""
    import mlflow

    import model_pipeline as mp

    db_uri = f"sqlite:///{tmp_path / 'test_mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", db_uri)
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "Test_Churn_Experiment")

    X_train, X_test, y_train, y_test, _, _ = prepare_data(
        sample_csv, test_size=0.25, random_state=42
    )
    model = LogisticRegression(max_iter=500, random_state=42)
    model.fit(X_train, y_train)

    mp.configure_mlflow(tracking_uri=db_uri, experiment_name="Test_Churn_Experiment")
    with mlflow.start_run(run_name="unit_test_run") as active_run:
        mlflow.log_param("model_type", "LogisticRegression")
        mlflow.sklearn.log_model(sk_model=model, name="model")
        metrics = evaluate_model(
            model,
            X_test,
            y_test,
            log_mlflow=True,
            artifacts_dir=str(tmp_path / "artifacts"),
        )
        run_id = active_run.info.run_id

    client = mlflow.tracking.MlflowClient(tracking_uri=db_uri)
    run_data = client.get_run(run_id).data
    assert run_data.params["model_type"] == "LogisticRegression"
    assert "accuracy" in run_data.metrics
    assert abs(run_data.metrics["accuracy"] - metrics["accuracy"]) < 1e-6
    assert os.path.exists(tmp_path / "artifacts" / "confusion_matrix.png")
