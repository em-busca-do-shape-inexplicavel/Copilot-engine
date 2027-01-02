"""Pré-processamento compartilhado pelo treino e pela inferência."""

import pandas as pd


def clean_text(text: pd.Series) -> pd.Series:
    """Remove ruído HTML e normaliza espaços."""
    return text.str.replace("<br>", " ", regex=False).str.replace(r"\s+", " ", regex=True).str.strip()
