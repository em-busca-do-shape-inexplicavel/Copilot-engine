"""Treinamento e comparação de modelos de triagem, com rastreamento no MLflow.

Uso:
    docker compose up -d mlflow
    python -m src.triage.train
"""

import mlflow
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src import config

# Modelos candidatos e respectivos hiperparâmetros. Cada entrada gera um run no MLflow.
CANDIDATES: dict[str, dict] = {
    "logreg": {"C": 1.0},
    "linear_svc": {"C": 0.5},
    "xgboost": {"n_estimators": 300, "max_depth": 6, "learning_rate": 0.1},
}


def clean_text(text: pd.Series) -> pd.Series:
    """Remove ruído HTML e normaliza espaços."""
    return text.str.replace("<br>", " ", regex=False).str.replace(r"\s+", " ", regex=True).str.strip()


def load_data() -> tuple[pd.Series, pd.Series]:
    """Carrega os tickets em inglês e retorna (texto, macro-categoria)."""
    df = pd.read_parquet(config.TRAIN_DATA)
    X = clean_text(df["text"])
    y = df["queue"].map(config.QUEUE_TO_CATEGORY)
    if y.isna().any():
        unknown = sorted(df.loc[y.isna(), "queue"].unique())
        raise ValueError(f"Filas sem mapeamento em QUEUE_TO_CATEGORY: {unknown}")
    return X, y


def build_pipeline(model_name: str, params: dict) -> Pipeline:
    """Monta o pipeline TF-IDF -> classificador para o modelo indicado."""
    # TODO: implementar
    raise NotImplementedError


def evaluate(pipeline: Pipeline, X_test: pd.Series, y_test: pd.Series) -> dict[str, float]:
    """Calcula as métricas de avaliação (accuracy, f1_macro)."""
    # TODO: implementar
    raise NotImplementedError


def train_and_log(
    model_name: str,
    params: dict,
    X_train: pd.Series,
    X_test: pd.Series,
    y_train: pd.Series,
    y_test: pd.Series,
) -> tuple[str, dict[str, float]]:
    """Treina um candidato dentro de um run do MLflow. Retorna (run_id, métricas)."""
    # TODO: implementar
    raise NotImplementedError


def main() -> None:
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(config.MLFLOW_EXPERIMENT)

    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.RANDOM_STATE
    )
    print(f"Treino: {len(X_train):,} | Teste: {len(X_test):,} | Classes: {y.nunique()}")

    results = {}
    for model_name, params in CANDIDATES.items():
        run_id, metrics = train_and_log(model_name, params, X_train, X_test, y_train, y_test)
        results[model_name] = (run_id, metrics)
        print(f"{model_name:<12} f1_macro={metrics['f1_macro']:.4f}  accuracy={metrics['accuracy']:.4f}")

    best_name, (best_run_id, best_metrics) = max(results.items(), key=lambda kv: kv[1][1]["f1_macro"])
    print(f"\nMelhor modelo: {best_name} (f1_macro={best_metrics['f1_macro']:.4f})")

    mlflow.register_model(f"runs:/{best_run_id}/model", config.REGISTERED_MODEL_NAME)


if __name__ == "__main__":
    main()
