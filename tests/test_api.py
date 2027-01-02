from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from src import config
from src.api import main


@pytest.fixture
def client_model(monkeypatch):
    model = Mock()
    loader = Mock(return_value=model)
    monkeypatch.setattr(main, "load_model", loader)
    with TestClient(main.app) as client:
        yield client, model
    loader.assert_called_once_with()


@pytest.mark.parametrize("category,technical", [(config.TECHNICAL_CATEGORY, True), ("rh", False)])
def test_predict(client_model, category, technical):
    client, model = client_model
    model.predict.return_value = [category]
    assert client.get("/health").json() == {"status": "ok"}
    response = client.post("/predict", json={"text": "  Network<br>  is\n down  "})
    assert response.status_code == 200
    assert response.json() == {"category": category, "is_technical": technical}
    assert model.predict.call_args.args[0].tolist() == ["Network is down"]


@pytest.mark.parametrize("text", ["", "  \n", "<br> \t<br>", None, 123, "x" * (config.MAX_TEXT_LENGTH + 1)])
def test_invalid_text(client_model, text):
    client, model = client_model
    assert client.post("/predict", json={"text": text}).status_code == 422
    model.predict.assert_not_called()


def test_limit_inclusive(client_model):
    client, model = client_model
    model.predict.return_value = ["rh"]
    assert client.post("/predict", json={"text": "x" * config.MAX_TEXT_LENGTH}).status_code == 200


def test_unavailable(monkeypatch):
    monkeypatch.setattr(main, "load_model", Mock(side_effect=RuntimeError("interno")))
    with TestClient(main.app) as client:
        assert client.get("/health").status_code == 503
        response = client.post("/predict", json={"text": "Help"})
        assert response.status_code == 503
        assert "interno" not in response.text


def test_prediction_error(client_model):
    client, model = client_model
    model.predict.side_effect = RuntimeError("interno")
    response = client.post("/predict", json={"text": "Help"})
    assert response.status_code == 500
    assert "interno" not in response.text
