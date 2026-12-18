# Корпоративний Travel-асистент (Практичне завдання №1)

Агентна система на базі **LangGraph** та **Gemini (`gemini-3.5-flash-lite`)** для планування корпоративних відряджень.

## Структура проєкту

- `tools.py` — 4 доменні інструменти (`search_flights`, `search_hotels`, `calculate_trip_budget`, `book_trip_and_pay`) із Pydantic v2 схемами, `@field_validator` та JSON-відповідями `{status, data/error}`.
- `safety.py` — захисні механізми (`max_steps=10`, `timeout=120` с, `LoopDetector`).
- `logger.py` — JSON-логер траєкторії (`trajectory.json`).
- `react_agent.py` — ReAct-агент у LangGraph (`LLM -> tools -> LLM`).
- `knowledge.py` — Agentic RAG на `ChromaDB` (8 документів про правила відряджень) та інструмент `search_travel_policies`.
- `plan_execute.py` — Plan-and-Execute агент (`planner -> executor -> replanner`) із `with_structured_output` (`Plan`, `ReplanDecision`) та `SqliteSaver`.
- `hitl.py` — Human-in-the-Loop з `interrupt_before=["risky_tools"]` для `book_trip_and_pay` (демонстрація `approve` і `reject`).
- `demo.py` — демонстраційний скрипт для запуску всіх сценаріїв.
- `tests/test_agent.py` — тести `pytest` (5 тестів валідації Pydantic-схем, тести інструментів, ChromaDB та ReAct-циклу).
- `Task_001_Bychkov_TravelAssistant.ipynb` — Jupyter Notebook із прикладами запуску.

## Інструкція запуску

1. Встановити залежності:
   ```bash
   pip install -r requirements.txt
   ```
2. Створити файл `.env` і додати ключ API:
   ```env
   GOOGLE_API_KEY=ваш_ключ_gemini
   ```
3. Запустити тести:
   ```bash
   pytest tests/test_agent.py -v
   ```
4. Запустити демонстрацію:
   ```bash
   python demo.py
   ```
