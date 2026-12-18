"""
Модульні тести (pytest) для перевірки Pydantic-схем, інструментів,
бази знань ChromaDB, захисних механізмів та базового ReAct-циклу.
"""

import json
import sys
import time
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage
from pydantic import ValidationError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from knowledge import TRAVEL_KNOWLEDGE_DOCS, KnowledgeQueryInput, search_travel_policies
from react_agent import run_react_agent
from safety import LoopDetector, is_max_steps_reached, is_timeout_reached
from tools import (
    BookTripInput,
    FlightSearchInput,
    HotelSearchInput,
    TripBudgetInput,
    book_trip_and_pay,
    calculate_trip_budget,
    search_flights,
    search_hotels,
)


# 1. Тести валідації Pydantic-схем (5 тестів)


def test_flight_search_schema():
    """Тест перевіряє коректні та некоректні дані для FlightSearchInput."""
    valid = FlightSearchInput(origin="Варшава", destination="Берлін", departure_date="2026-12-22")
    assert valid.origin == "Варшава"

    with pytest.raises(ValidationError):
        FlightSearchInput(origin="Варшава", destination="Берлін", departure_date="22.12.2026")


def test_hotel_search_schema():
    """Тест перевіряє коректні та некоректні дані для HotelSearchInput."""
    valid = HotelSearchInput(city="Берлін", nights=3, min_stars=3)
    assert valid.nights == 3

    with pytest.raises(ValidationError):
        HotelSearchInput(city="Берлін", nights=0)


def test_trip_budget_schema():
    """Тест перевіряє коректні та некоректні дані для TripBudgetInput."""
    valid = TripBudgetInput(flight_cost_eur=140.0, hotel_price_per_night_eur=115.0, nights=3)
    assert valid.flight_cost_eur == 140.0

    with pytest.raises(ValidationError):
        TripBudgetInput(flight_cost_eur=25000.0, hotel_price_per_night_eur=100.0, nights=2)


def test_book_trip_schema():
    """Тест перевіряє валідацію останніх 4 цифр картки у BookTripInput."""
    valid = BookTripInput(
        employee_name="Олександр Бичков",
        flight_id="LH-1491",
        hotel_id="HTL-BER-01",
        total_cost_eur=485.0,
        corporate_card_last4="4821",
    )
    assert valid.corporate_card_last4 == "4821"

    with pytest.raises(ValidationError):
        BookTripInput(
            employee_name="Олександр Бичков",
            flight_id="LH-1491",
            hotel_id="HTL-BER-01",
            total_cost_eur=485.0,
            corporate_card_last4="12ab",
        )


def test_knowledge_query_schema():
    """Тест перевіряє мінімальну довжину запиту у KnowledgeQueryInput."""
    valid = KnowledgeQueryInput(query="добові у Німеччині", top_k=2)
    assert valid.top_k == 2

    with pytest.raises(ValidationError):
        KnowledgeQueryInput(query="аб")


# 2. Тести інструментів та бази знань


def test_domain_tools_json_output():
    """Тест перевіряє стандартний JSON-формат відповідей усіх інструментів."""
    flight_ok = json.loads(
        search_flights.invoke({"origin": "Варшава", "destination": "Берлін", "departure_date": "2026-12-22"})
    )
    assert flight_ok["status"] == "ok"

    flight_err = json.loads(
        search_flights.invoke({"origin": "Варшава", "destination": "Лондон", "departure_date": "2026-12-22"})
    )
    assert flight_err["status"] == "error"

    hotel_ok = json.loads(search_hotels.invoke({"city": "Берлін", "nights": 3}))
    assert hotel_ok["status"] == "ok"

    budget_ok = json.loads(
        calculate_trip_budget.invoke({"flight_cost_eur": 140.0, "hotel_price_per_night_eur": 115.0, "nights": 3})
    )
    assert budget_ok["status"] == "ok"
    assert budget_ok["data"]["total_budget_eur"] == 745.0

    book_ok = json.loads(
        book_trip_and_pay.invoke(
            {
                "employee_name": "Олександр Бичков",
                "flight_id": "LH-1491",
                "hotel_id": "HTL-BER-01",
                "total_cost_eur": 485.0,
                "corporate_card_last4": "4821",
            }
        )
    )
    assert book_ok["status"] == "ok"
    assert book_ok["data"]["booking_status"] == "confirmed"


def test_rag_knowledge_base():
    """Тест перевіряє наявність >= 8 документів та пошук через ChromaDB."""
    assert len(TRAVEL_KNOWLEDGE_DOCS) >= 8
    res = json.loads(search_travel_policies.invoke({"query": "добові Німеччина", "top_k": 2}))
    assert res["status"] == "ok"
    assert len(res["data"]["results"]) == 2


# 3. Тести захисних механізмів та базового ReAct-циклу


def test_safety_and_react_cycle(tmp_path):
    """Тест перевіряє роботу захисних механізмів і цикл LLM -> tools -> LLM з mock LLM."""
    detector = LoopDetector(max_repeats=2)
    assert detector.is_loop("search_flights", {"origin": "Варшава"}) is False
    assert detector.is_loop("search_flights", {"origin": "Варшава"}) is False
    assert detector.is_loop("search_flights", {"origin": "Варшава"}) is True
    assert is_max_steps_reached(10, 10) is True
    assert is_timeout_reached(time.monotonic() - 125.0, 120.0) is True

    class MockLLM:
        """Фіктивна модель імітує один виклик інструмента та фінальну відповідь."""

        def __init__(self) -> None:
            self.calls = 0

        def bind_tools(self, tools):
            return self

        def invoke(self, messages):
            self.calls += 1
            if self.calls == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "search_hotels", "args": {"city": "Берлін", "nights": 2}, "id": "call_1"}
                    ],
                )
            return AIMessage(content="Знайдено готель Motel One Berlin за 115 EUR/ніч.")

    traj_path = tmp_path / "trajectory.json"
    result = run_react_agent(query="Знайди готель у Берліні", llm=MockLLM(), trajectory_path=traj_path)
    assert result["status"] == "completed"
    assert result["steps"] == 2
    assert traj_path.exists()
