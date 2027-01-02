"""API de triagem de tickets em inglês."""

import logging
from contextlib import asynccontextmanager
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field, field_validator

from src import config
from src.triage.inference import load_model, predict_category
from src.triage.preprocessing import clean_text

logger = logging.getLogger(__name__)


class Ticket(BaseModel):
    text: str = Field(min_length=1, max_length=config.MAX_TEXT_LENGTH)

    @field_validator("text")
    @classmethod
    def normalize(cls, value: str) -> str:
        cleaned = clean_text(pd.Series([value])).iloc[0]
        if not cleaned:
            raise ValueError("O texto do ticket está vazio")
        return cleaned


class Prediction(BaseModel):
    category: str
    is_technical: bool


class Health(BaseModel):
    status: Literal["ok"] = "ok"


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        app.state.model = load_model()
    except Exception:
        logger.exception("Falha ao carregar o classificador")
        app.state.model = None
    yield
    app.state.model = None


app = FastAPI(title="Triagem de tickets", lifespan=lifespan)


def require_model(request: Request):
    model = request.app.state.model
    if model is None:
        raise HTTPException(status_code=503, detail="Classificador indisponível")
    return model


@app.get("/health")
def health(request: Request) -> Health:
    require_model(request)
    return Health()


@app.post("/predict")
def predict(ticket: Ticket, request: Request) -> Prediction:
    model = require_model(request)
    try:
        category = predict_category(model, ticket.text)
    except Exception as exc:
        logger.exception("Falha na classificação")
        raise HTTPException(status_code=500, detail="Falha na classificação") from exc
    return Prediction(category=category, is_technical=category == config.TECHNICAL_CATEGORY)
