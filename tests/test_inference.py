from unittest.mock import Mock

import mlflow
import pytest
from fastapi.testclient import TestClient
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline

from src import config
from src.api.main import app
from src.triage import inference


def test_registry_version(monkeypatch):
    monkeypatch.setattr(config, "MODEL_VERSION", "17")
    monkeypatch.setattr(config, "MODEL_PATH", "")
    client = Mock()
    monkeypatch.setattr(inference, "mlflow", client)
    tracking = client.set_tracking_uri
    loader = client.sklearn.load_model
    assert inference.load_model() is loader.return_value
    tracking.assert_called_once_with(config.MLFLOW_TRACKING_URI)
    loader.assert_called_once_with("models:/triage-classifier/17")


@pytest.mark.parametrize("version,path", [("", ""), ("latest", ""), ("0", ""), ("2", "models/v2")])
def test_invalid_source(monkeypatch, version, path):
    monkeypatch.setattr(config, "MODEL_VERSION", version)
    monkeypatch.setattr(config, "MODEL_PATH", path)
    with pytest.raises(ValueError):
        inference.load_model()


def test_local_export(tmp_path, monkeypatch):
    path = tmp_path / "v3"
    pipeline = Pipeline([("tfidf", TfidfVectorizer()), ("clf", ComplementNB())])
    pipeline.fit(["network outage", "invoice payment"], [config.TECHNICAL_CATEGORY, "financeiro"])
    mlflow.sklearn.save_model(pipeline, str(path), pip_requirements=[])
    monkeypatch.setattr(config, "MODEL_VERSION", "")
    monkeypatch.setattr(config, "MODEL_PATH", str(path))
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        response = client.post("/predict", json={"text": "network<br>outage"})
        assert response.json() == {"category": config.TECHNICAL_CATEGORY, "is_technical": True}

def test_versioned_registry(tmp_path, monkeypatch):
    uri = f"sqlite:///{tmp_path.as_posix()}/registry.db"
    monkeypatch.setattr(config, "MLFLOW_TRACKING_URI", uri)
    monkeypatch.setattr(config, "MODEL_PATH", "")
    monkeypatch.setattr(config, "MODEL_VERSION", "1")
    original_uri = mlflow.get_tracking_uri()
    try:
        mlflow.set_tracking_uri(uri)
        registry = mlflow.MlflowClient()
        registry.create_registered_model(config.REGISTERED_MODEL_NAME)
        for version, labels in enumerate([["tecnico", "rh"], ["rh", "tecnico"]], 1):
            pipeline = Pipeline([("tfidf", TfidfVectorizer()), ("clf", ComplementNB())])
            pipeline.fit(["network outage", "vacation request"], labels)
            path = tmp_path / f"v{version}"
            mlflow.sklearn.save_model(pipeline, str(path), pip_requirements=[])
            registry.create_model_version(config.REGISTERED_MODEL_NAME, path.as_uri())
        with TestClient(app) as client:
            result = client.post("/predict", json={"text": "network outage"})
            assert result.json() == {"category": "tecnico", "is_technical": True}
    finally:
        mlflow.set_tracking_uri(original_uri)
