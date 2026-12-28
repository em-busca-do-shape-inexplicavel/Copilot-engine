"""Baixa o dataset de tickets de suporte do Hugging Face.

Dataset: Tobi-Bueck/customer-support-tickets (licença CC BY-NC 4.0 — uso acadêmico OK).

Reprodutibilidade de dados: depois de baixar, conferimos o hash SHA-256 do arquivo.
Se o autor alterar o dataset no futuro, o hash muda e o script avisa — assim você
nunca treina, sem perceber, em dados diferentes dos que geraram suas métricas.

Uso:
    python -m src.triage.download_data
"""

import hashlib
from pathlib import Path
from urllib.request import urlretrieve

REPO = "Tobi-Bueck/customer-support-tickets"
URL = f"https://huggingface.co/api/datasets/{REPO}/parquet/default/train/0.parquet"
EXPECTED_SHA256 = "b7256c3a9ab942d3b3f4b4f98ee5571a93351580a759f9569a2c2b44cdc668d9"

RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
DEST = RAW_DIR / "tickets.parquet"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if not DEST.exists():
        print(f"Baixando {REPO} ...")
        urlretrieve(URL, DEST)

    digest = sha256(DEST)
    if digest != EXPECTED_SHA256:
        raise SystemExit(
            f"ATENÇÃO: hash diferente do esperado — o dataset mudou na origem.\n"
            f"  esperado: {EXPECTED_SHA256}\n  obtido:   {digest}"
        )
    print(f"OK: {DEST} ({DEST.stat().st_size / 1e6:.1f} MB, hash conferido)")


if __name__ == "__main__":
    main()
