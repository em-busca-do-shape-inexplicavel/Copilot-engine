"""Configuração central do projeto: caminhos, MLflow e definição da variável-alvo."""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

# Caminhos
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
TRAIN_DATA = DATA_PROCESSED / "tickets_en.parquet"
DRIFT_DATA = DATA_PROCESSED / "tickets_de_drift.parquet"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

# MLflow
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MLFLOW_EXPERIMENT = "triagem-tickets"
REGISTERED_MODEL_NAME = "triage-classifier"
MODEL_VERSION = os.getenv("MODEL_VERSION", "").strip()
MODEL_PATH = os.getenv("MODEL_PATH", "").strip()
MAX_TEXT_LENGTH = int(os.getenv("MAX_TEXT_LENGTH", "1000"))
if MAX_TEXT_LENGTH < 1:
    raise ValueError("MAX_TEXT_LENGTH deve ser positivo")

# Variável-alvo: filas originais -> macro-categorias (ver notebooks/01_eda.ipynb, seção 10)
QUEUE_TO_CATEGORY = {
    "Technical Support": "tecnico",
    "IT Support": "tecnico",
    "Product Support": "tecnico",
    "Service Outages and Maintenance": "tecnico",
    "Billing and Payments": "financeiro",
    "Returns and Exchanges": "comercial",
    "Sales and Pre-Sales": "comercial",
    "Customer Service": "atendimento",
    "General Inquiry": "atendimento",
    "Human Resources": "rh",
}
TECHNICAL_CATEGORY = "tecnico"

# Reprodutibilidade
RANDOM_STATE = 42
TEST_SIZE = 0.2
