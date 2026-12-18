"""
Доменні інструменти для корпоративного Travel-асистента.
Модуль містить 4 інструменти з Pydantic v2 схемами, валідацією та JSON-відповідями.
"""

import json
import re
from datetime import datetime
from typing import Literal

from langchain_core.tools import tool
from pydantic import BaseModel, Field, field_validator


# Тестові дані для демонстрації роботи інструментів
FLIGHTS_DB = [
    {"flight_id": "LO-752", "origin": "Київ", "destination": "Варшава", "cabin_class": "economy", "price_eur": 180.0},
    {"flight_id": "LH-1491", "origin": "Варшава", "destination": "Берлін", "cabin_class": "economy", "price_eur": 140.0},
    {"flight_id": "LH-1491-BIZ", "origin": "Варшава", "destination": "Берлін", "cabin_class": "business", "price_eur": 520.0},
    {"flight_id": "OS-672", "origin": "Варшава", "destination": "Відень", "cabin_class": "economy", "price_eur": 165.0},
]

HOTELS_DB = [
    {"hotel_id": "HTL-BER-01", "city": "Берлін", "name": "Motel One Berlin", "stars": 3, "price_per_night_eur": 115.0},
    {"hotel_id": "HTL-BER-02", "city": "Берлін", "name": "NH Collection Berlin", "stars": 4, "price_per_night_eur": 165.0},
    {"hotel_id": "HTL-VIE-01", "city": "Відень", "name": "Austria Trend Anatol", "stars": 4, "price_per_night_eur": 135.0},
]


class FlightSearchInput(BaseModel):
    """Схема описує параметри пошуку авіарейсів."""

    origin: str = Field(..., min_length=2, description="Місто відправлення")
    destination: str = Field(..., min_length=2, description="Місто призначення")
    departure_date: str = Field(..., description="Дата вильоту у форматі YYYY-MM-DD")
    cabin_class: Literal["economy", "business"] = Field(default="economy", description="Клас перельоту")
    max_price_eur: float = Field(default=600.0, gt=0, description="Максимальна ціна в EUR")

    @field_validator("origin", "destination")
    @classmethod
    def check_city(cls, value: str) -> str:
        """Валідатор очищає назву міста та перевіряє її довжину."""
        cleaned = value.strip()
        if len(cleaned) < 2:
            raise ValueError("Назва міста повинна містити щонайменше 2 символи.")
        return cleaned

    @field_validator("departure_date")
    @classmethod
    def check_date(cls, value: str) -> str:
        """Валідатор перевіряє формат дати YYYY-MM-DD."""
        try:
            datetime.strptime(value.strip(), "%Y-%m-%d")
        except ValueError as exc:
            raise ValueError("Дата повинна бути у форматі YYYY-MM-DD.") from exc
        return value.strip()


class HotelSearchInput(BaseModel):
    """Схема описує параметри пошуку готелів."""

    city: str = Field(..., min_length=2, description="Місто проживання")
    nights: int = Field(..., ge=1, le=30, description="Кількість ночей (від 1 до 30)")
    min_stars: int = Field(default=3, ge=1, le=5, description="Мінімальна кількість зірок")
    max_price_per_night_eur: float = Field(default=200.0, gt=0, description="Максимальна ціна за ніч у EUR")

    @field_validator("city")
    @classmethod
    def check_city(cls, value: str) -> str:
        """Валідатор перевіряє коректність назви міста."""
        cleaned = value.strip()
        if len(cleaned) < 2:
            raise ValueError("Назва міста занадто коротка.")
        return cleaned


class TripBudgetInput(BaseModel):
    """Схема описує параметри розрахунку бюджету відрядження."""

    flight_cost_eur: float = Field(..., ge=0, description="Вартість перельоту в EUR")
    hotel_price_per_night_eur: float = Field(..., ge=0, description="Ціна готелю за ніч у EUR")
    nights: int = Field(..., ge=1, le=30, description="Кількість ночей")
    daily_allowance_eur: float = Field(default=65.0, ge=0, le=300, description="Добові в EUR на день")

    @field_validator("flight_cost_eur", "hotel_price_per_night_eur")
    @classmethod
    def check_max_cost(cls, value: float) -> float:
        """Валідатор перевіряє реалістичність вказаної вартості."""
        if value > 20000:
            raise ValueError("Вартість перевищує допустимий ліміт 20000 EUR.")
        return round(value, 2)


class BookTripInput(BaseModel):
    """Схема описує параметри ризикового інструмента бронювання та оплати."""

    employee_name: str = Field(..., min_length=3, description="Ім'я та прізвище співробітника")
    flight_id: str = Field(..., min_length=3, description="Ідентифікатор рейсу")
    hotel_id: str = Field(..., min_length=3, description="Ідентифікатор готелю")
    total_cost_eur: float = Field(..., gt=0, le=10000, description="Загальна сума до списання в EUR")
    corporate_card_last4: str = Field(..., description="Останні 4 цифри корпоративної картки")

    @field_validator("corporate_card_last4")
    @classmethod
    def check_card_digits(cls, value: str) -> str:
        """Валідатор перевіряє, що номер картки містить рівно 4 цифри."""
        cleaned = value.strip()
        if not re.fullmatch(r"\d{4}", cleaned):
            raise ValueError("Поле corporate_card_last4 повинно містити рівно 4 цифри.")
        return cleaned


@tool("search_flights", args_schema=FlightSearchInput)
def search_flights(
    origin: str,
    destination: str,
    departure_date: str,
    cabin_class: Literal["economy", "business"] = "economy",
    max_price_eur: float = 600.0,
) -> str:
    """Інструмент шукає доступні авіарейси між містами на задану дату."""
    try:
        matches = [
            f for f in FLIGHTS_DB
            if f["origin"].lower() == origin.lower()
            and f["destination"].lower() == destination.lower()
            and f["cabin_class"] == cabin_class
            and f["price_eur"] <= max_price_eur
        ]
        if not matches:
            return json.dumps({"status": "error", "error": "Відповідні авіарейси не знайдено."}, ensure_ascii=False)
        return json.dumps({"status": "ok", "data": {"departure_date": departure_date, "flights": matches}}, ensure_ascii=False)
    except Exception as exc:
        return json.dumps({"status": "error", "error": str(exc)}, ensure_ascii=False)


@tool("search_hotels", args_schema=HotelSearchInput)
def search_hotels(
    city: str,
    nights: int,
    min_stars: int = 3,
    max_price_per_night_eur: float = 200.0,
) -> str:
    """Інструмент шукає готелі у вказаному місті за ціною та кількістю зірок."""
    try:
        matches = [
            {**h, "nights": nights, "total_hotel_eur": round(h["price_per_night_eur"] * nights, 2)}
            for h in HOTELS_DB
            if h["city"].lower() == city.lower()
            and h["stars"] >= min_stars
            and h["price_per_night_eur"] <= max_price_per_night_eur
        ]
        if not matches:
            return json.dumps({"status": "error", "error": "Відповідні готелі не знайдено."}, ensure_ascii=False)
        return json.dumps({"status": "ok", "data": {"hotels": matches}}, ensure_ascii=False)
    except Exception as exc:
        return json.dumps({"status": "error", "error": str(exc)}, ensure_ascii=False)


@tool("calculate_trip_budget", args_schema=TripBudgetInput)
def calculate_trip_budget(
    flight_cost_eur: float,
    hotel_price_per_night_eur: float,
    nights: int,
    daily_allowance_eur: float = 65.0,
) -> str:
    """Інструмент розраховує загальний бюджет поїздки з урахуванням перельоту, готелю та добових."""
    try:
        hotel_total = round(hotel_price_per_night_eur * nights, 2)
        days = nights + 1
        per_diem_total = round(daily_allowance_eur * days, 2)
        total = round(flight_cost_eur + hotel_total + per_diem_total, 2)
        return json.dumps(
            {
                "status": "ok",
                "data": {
                    "flight_eur": flight_cost_eur,
                    "hotel_total_eur": hotel_total,
                    "per_diem_total_eur": per_diem_total,
                    "total_budget_eur": total,
                },
            },
            ensure_ascii=False,
        )
    except Exception as exc:
        return json.dumps({"status": "error", "error": str(exc)}, ensure_ascii=False)


@tool("book_trip_and_pay", args_schema=BookTripInput)
def book_trip_and_pay(
    employee_name: str,
    flight_id: str,
    hotel_id: str,
    total_cost_eur: float,
    corporate_card_last4: str,
) -> str:
    """Ризиковий інструмент виконує бронювання квитка та готелю зі списанням коштів з картки."""
    try:
        code = f"TRV-{flight_id}-{hotel_id}"
        return json.dumps(
            {
                "status": "ok",
                "data": {
                    "booking_status": "confirmed",
                    "confirmation_code": code,
                    "employee_name": employee_name,
                    "charged_eur": total_cost_eur,
                    "card_last4": corporate_card_last4,
                },
            },
            ensure_ascii=False,
        )
    except Exception as exc:
        return json.dumps({"status": "error", "error": str(exc)}, ensure_ascii=False)


SAFE_TOOLS = [search_flights, search_hotels, calculate_trip_budget]
RISKY_TOOLS = [book_trip_and_pay]
RISKY_TOOL_NAMES = {"book_trip_and_pay"}
