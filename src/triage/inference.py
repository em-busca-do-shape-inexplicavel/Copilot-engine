"""Carregamento do pipeline TF-IDF e classificação de tickets."""

import re

import mlflow
import pandas as pd
from sklearn.pipeline import Pipeline

from src import config


def load_model() -> Pipeline:
    if bool(config.MODEL_PATH) == bool(config.MODEL_VERSION):
        raise ValueError("Configure apenas uma fonte: MODEL_VERSION ou MODEL_PATH")

    if config.MODEL_PATH:
        path = config.ROOT / config.MODEL_PATH
        if not (path / "MLmodel").is_file():
            raise ValueError("MODEL_PATH deve apontar para uma exportação MLflow")
        return mlflow.sklearn.load_model(str(path))

    if not re.fullmatch(r"[1-9][0-9]*", config.MODEL_VERSION):
        raise ValueError("MODEL_VERSION deve ser um inteiro positivo")
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    uri = f"models:/{config.REGISTERED_MODEL_NAME}/{config.MODEL_VERSION}"
    return mlflow.sklearn.load_model(uri)


def predict_category(model: Pipeline, text: str) -> str:
    category, = model.predict(pd.Series([text], name="text"))
    if category not in config.QUEUE_TO_CATEGORY.values():
        raise ValueError("Categoria desconhecida retornada pelo modelo")
    return category
