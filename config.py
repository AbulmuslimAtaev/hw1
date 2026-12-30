"""Константы одного эксперимента. Для обоих методов используется один E5."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
WORK = ROOT / "work"
RESULTS = ROOT / "results"
PDF_URL = "https://repo.postgrespro.ru/doc/pgsql/17.6/ru/postgres-A4.pdf"
PDF_SHA = "7933302998e178d3f7107d7bb44029f16d81551365a5252fd05d3e06ed9a06ae"
FIRST_PAGE, LAST_PAGE = 76, 158  # Нумерация с 1 в PDF, на листах 48–130.
MODEL_ID = "Xenova/multilingual-e5-small"
REVISION = "761b726dd34fb83930e26aab4e9ac3899aa1fa78"
MODEL_URL = f"https://huggingface.co/{MODEL_ID}/resolve/{REVISION}"
MODEL_SHA = "f80102d3f2a1229f387d3c81909990d8945513e347b0eab049f7de3c6f98c193"
TOKENIZER_SHA = "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39"
CHUNK_SIZE = 200
PARENT_PENALTY = 0.05
METHODS = ("baseline", "structure-aware")
