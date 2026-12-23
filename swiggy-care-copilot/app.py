"""Part F: FastAPI service. Start with:  uvicorn app:app --host 127.0.0.1 --port 8000"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.agent import new_session, run_agent
from src.features import NOMINAL_CATEGORIES
from src.predict import RISK_THRESHOLD, load_model, predict_one
from src.text import classify_ticket

MODEL_VERSION = "v2"
app = FastAPI(title="Swiggy Care Copilot")
SESSIONS = {}


class OrderIn(BaseModel):
    model_config = ConfigDict(extra="ignore")
    order_id: str = Field(pattern=r"^ORD\d{6}$")
    customer_id: str = Field(pattern=r"^C\d{4}$")
    order_date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    order_hour: int = Field(ge=0, le=23)
    city: str
    city_tier: str
    cuisine_category: str
    membership_level: str
    payment_mode: str
    weather: str
    items_count: int = Field(ge=1)
    order_value_inr: float = Field(gt=0)
    delivery_distance_km: float = Field(ge=0)
    promised_eta_min: float = Field(gt=0)
    actual_delivery_min: float = Field(gt=0)
    restaurant_rating: float = Field(ge=1, le=5)
    customer_age: float = Field(ge=18, le=120)
    customer_tenure_days: float = Field(ge=0)
    orders_last_90d: float = Field(ge=0)
    avg_order_value_inr: float = Field(ge=0)
    is_high_value_order: bool | None = None

    @field_validator("city_tier", "cuisine_category", "payment_mode", "weather")
    @classmethod
    def known_category(cls, value, info):
        if value not in NOMINAL_CATEGORIES[info.field_name]:
            raise ValueError(f"must be one of {NOMINAL_CATEGORIES[info.field_name]}")
        return value

    @field_validator("membership_level")
    @classmethod
    def known_level(cls, value):
        if value not in ("Basic", "Silver", "Gold"):
            raise ValueError("must be Basic, Silver or Gold")
        return value


class TicketIn(BaseModel):
    text: str = Field(min_length=1, max_length=2000, pattern=r"\S")


class AskIn(BaseModel):
    message: str = Field(min_length=1, max_length=2000, pattern=r"\S")
    session_id: str = Field(min_length=1, max_length=64)


@app.get("/health")
def health():
    return {"status": "ok", "model_version": MODEL_VERSION, "model": load_model(MODEL_VERSION)["name"]}


@app.post("/predict-risk")
def predict_risk(order: OrderIn):
    try:
        probability = predict_one(order.model_dump(exclude_none=True), MODEL_VERSION)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error))
    return {"order_id": order.order_id, "risk_probability": probability, "risk_threshold": RISK_THRESHOLD,
            "high_risk": probability >= RISK_THRESHOLD}


@app.post("/triage")
def triage(ticket: TicketIn):
    category, confidence = classify_ticket(ticket.text)
    return {"category": category, "confidence": confidence}


@app.post("/ask")
def ask(request: AskIn):
    session = SESSIONS.setdefault(request.session_id, new_session())
    result = run_agent(request.message, session)
    return {"answer": result["answer"], "trace": result["trace"]}
