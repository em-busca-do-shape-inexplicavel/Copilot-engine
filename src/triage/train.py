"""Treinamento e comparação de modelos de triagem, com rastreamento no MLflow.

Uso:
    docker compose up -d mlflow
    python -m src.triage.train
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mlflow
from mlflow.models import infer_signature
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src import config

TFIDF_PARAMS = {"ngram_range": (1, 2), "min_df": 2, "sublinear_tf": True}

# Modelos candidatos e respectivos hiperparâmetros. Cada entrada gera um run no MLflow.
CANDIDATES: dict[str, dict] = {
    "logreg": {"alpha": 1.0},
    "linear_svc": {"C": 0.5},
    "complement_nb": {"alpha": 0.3},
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

    vectorizer = TfidfVectorizer(**TFIDF_PARAMS)

    if model_name == "logreg":
        classifier = LogisticRegression(
            **params,
            class_weight="balanced",
            max_iter=2000,
            random_state=config.RANDOM_STATE,
        )
    elif model_name == "linear_svc":
        classifier = LinearSVC(
            **params,
            class_weight="balanced",
            max_iter=2000,
            random_state=config.RANDOM_STATE,
        )
    elif model_name == "complement_nb":
        classifier = ComplementNB(**params)
    else:
        raise ValueError(f"Modelo desconhecido: {model_name}")

    return Pipeline([
        ("tfidf", vectorizer),
        ("clf", classifier),
    ])


def evaluate(pipeline: Pipeline, X_test: pd.Series, y_test: pd.Series) -> dict[str, float]:
    """Calcula as métricas de avaliação no conjunto de teste."""
    y_pred = pipeline.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1_macro": f1_score(y_test, y_pred, average="macro"),
        "f1_weighted": f1_score(y_test, y_pred, average="weighted"),
    }
    per_class = f1_score(y_test, y_pred, average=None, labels=sorted(y_test.unique()))
    for label, value in zip(sorted(y_test.unique()), per_class):
        metrics[f"f1_{label}"] = value
    return metrics


def log_evaluation_artifacts(pipeline: Pipeline, X_test: pd.Series, y_test: pd.Series) -> None:
    """Registra relatório de classificação e matriz de confusão no run ativo."""
    y_pred = pipeline.predict(X_test)
    mlflow.log_text(classification_report(y_test, y_pred, digits=4), "classification_report.txt")

    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, normalize="true", values_format=".0%", cmap="Blues", colorbar=False, ax=ax
    )
    ax.set_title("Matriz de confusão (normalizada por classe real)")
    ax.set_xlabel("Predito")
    ax.set_ylabel("Real")
    fig.tight_layout()
    mlflow.log_figure(fig, "confusion_matrix.png")
    plt.close(fig)


def train_and_log(
    model_name: str,
    params: dict,
    X_train: pd.Series,
    X_test: pd.Series,
    y_train: pd.Series,
    y_test: pd.Series,
) -> tuple[str, dict[str, float]]:
    """Treina um candidato dentro de um run do MLflow. Retorna (model_uri, métricas)."""
    with mlflow.start_run(run_name=model_name):
        mlflow.set_tags({"model_family": model_name, "target": "macro_category", "language": "en"})
        mlflow.log_params({
            "model": model_name,
            **{f"clf_{k}": v for k, v in params.items()},
            **{f"tfidf_{k}": v for k, v in TFIDF_PARAMS.items()},
            "n_train": len(X_train),
            "n_test": len(X_test),
            "n_classes": y_train.nunique(),
        })

        pipeline = build_pipeline(model_name, params)
        pipeline.fit(X_train, y_train)

        metrics = evaluate(pipeline, X_test, y_test)
        mlflow.log_metrics(metrics)
        log_evaluation_artifacts(pipeline, X_test, y_test)

        model_info = mlflow.sklearn.log_model(
            pipeline,
            name="model",
            signature=infer_signature(X_train.iloc[:3], pipeline.predict(X_train.iloc[:3])),
        )

    return model_info.model_uri, metrics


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
        model_uri, metrics = train_and_log(model_name, params, X_train, X_test, y_train, y_test)
        results[model_name] = (model_uri, metrics)
        print(f"{model_name:<12} f1_macro={metrics['f1_macro']:.4f}  accuracy={metrics['accuracy']:.4f}")

    best_name, (best_model_uri, best_metrics) = max(results.items(), key=lambda kv: kv[1][1]["f1_macro"])
    print(f"\nMelhor modelo: {best_name} (f1_macro={best_metrics['f1_macro']:.4f})")

    mlflow.register_model(best_model_uri, config.REGISTERED_MODEL_NAME)


if __name__ == "__main__":
    main()
