"""
Модуль реалізує Agentic RAG на основі ChromaDB із базою знань із 8 документів.
"""

import json
from pathlib import Path
from typing import Optional

import chromadb
from langchain_core.tools import tool
from pydantic import BaseModel, Field, field_validator

DEFAULT_CHROMA_DIR = Path(__file__).resolve().parent / "chroma_db"
COLLECTION_NAME = "travel_policies"

TRAVEL_KNOWLEDGE_DOCS: list[dict[str, str]] = [
    {
        "id": "doc_01_per_diem_eu",
        "title": "Добові витрати у країнах ЄС",
        "content": "Стандартна ставка добових у країнах ЄС становить 65 EUR на добу. Для Німеччини та Франції діє ставка 75 EUR на добу.",
    },
    {
        "id": "doc_02_per_diem_other",
        "title": "Добові у США та Великій Британії",
        "content": "Для відряджень до США та Великої Британії ставка добових становить 95 EUR на добу за наявності чеків.",
    },
    {
        "id": "doc_03_flight_class",
        "title": "Правила вибору класу перельоту",
        "content": "Стандартний клас перельоту — Economy. Бізнес-клас дозволяється лише для поїздок тривалістю від 7 днів за погодженням керівника.",
    },
    {
        "id": "doc_04_hotel_limits",
        "title": "Ліміти вартості готелів",
        "content": "Компанія рекомендує готелі категорії 3–4 зірки вартістю до 170 EUR за ніч у стандартних містах ЄС.",
    },
    {
        "id": "doc_05_visa_schengen",
        "title": "Правила перетину кордону Шенгену",
        "content": "Співробітник повинен мати дійсний біометричний паспорт, підтвердження готелю та зворотний квиток.",
    },
    {
        "id": "doc_06_insurance",
        "title": "Медичне страхування",
        "content": "Перед закордонним відрядженням обов'язково оформлюється страховий поліс із покриттям не менше 30 000 EUR.",
    },
    {
        "id": "doc_07_taxi",
        "title": "Компенсація витрат на таксі",
        "content": "Компанія компенсує таксі з аеропорту до готелю у межах 50 EUR за умови надання електронного чеку.",
    },
    {
        "id": "doc_08_reporting",
        "title": "Подання авансового звіту",
        "content": "Авансовий звіт подається у бухгалтерію протягом 5 робочих днів після повернення разом із посадковими талонами.",
    },
]


def get_knowledge_collection(persist_dir: Optional[str | Path] = None):
    """Функція створює або відкриває колекцію ChromaDB та завантажує до неї документи."""
    db_path = Path(persist_dir) if persist_dir else DEFAULT_CHROMA_DIR
    db_path.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(db_path))
    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    if collection.count() < len(TRAVEL_KNOWLEDGE_DOCS):
        collection.upsert(
            ids=[d["id"] for d in TRAVEL_KNOWLEDGE_DOCS],
            documents=[f"{d['title']}. {d['content']}" for d in TRAVEL_KNOWLEDGE_DOCS],
            metadatas=[{"title": d["title"]} for d in TRAVEL_KNOWLEDGE_DOCS],
        )
    return collection


class KnowledgeQueryInput(BaseModel):
    """Схема описує пошуковий запит до бази знань Travel-політик."""

    query: str = Field(..., min_length=3, description="Пошуковий запит українською мовою")
    top_k: int = Field(default=3, ge=1, le=5, description="Кількість результатів пошуку")

    @field_validator("query")
    @classmethod
    def check_query(cls, value: str) -> str:
        """Валідатор перевіряє, що пошуковий запит не є порожнім."""
        cleaned = value.strip()
        if len(cleaned) < 3:
            raise ValueError("Запит повинен містити щонайменше 3 символи.")
        return cleaned


@tool("search_travel_policies", args_schema=KnowledgeQueryInput)
def search_travel_policies(query: str, top_k: int = 3) -> str:
    """Інструмент шукає корпоративні правила відряджень у векторній базі ChromaDB."""
    try:
        collection = get_knowledge_collection()
        results = collection.query(query_texts=[query], n_results=top_k)
        docs = results.get("documents", [[]])[0]
        ids = results.get("ids", [[]])[0]
        items = [{"id": doc_id, "content": doc_text} for doc_id, doc_text in zip(ids, docs)]
        return json.dumps({"status": "ok", "data": {"results": items}}, ensure_ascii=False)
    except Exception as exc:
        return json.dumps({"status": "error", "error": str(exc)}, ensure_ascii=False)
