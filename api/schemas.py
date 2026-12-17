"""Contrat d'entrée / sortie de l'API (validé par Pydantic)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class Application(BaseModel):
    """Une demande d'ouverture de compte. Les valeurs -1 signifient « inconnu »."""

    income: float = Field(..., ge=0, le=1, description="Revenu annuel, en décile (0.1 à 0.9)")
    name_email_similarity: float = Field(..., ge=0, le=1)
    prev_address_months_count: int = Field(..., ge=-1)
    current_address_months_count: int = Field(..., ge=-1)
    customer_age: int = Field(..., ge=0, le=120, description="Âge, arrondi à la dizaine")
    days_since_request: float = Field(..., ge=0)
    intended_balcon_amount: float
    payment_type: str
    zip_count_4w: int = Field(..., ge=0)
    velocity_6h: float
    velocity_24h: float = Field(..., ge=0)
    velocity_4w: float = Field(..., ge=0)
    bank_branch_count_8w: int = Field(..., ge=0)
    date_of_birth_distinct_emails_4w: int = Field(..., ge=0)
    employment_status: str
    credit_risk_score: float
    email_is_free: int = Field(..., ge=0, le=1)
    housing_status: str
    phone_home_valid: int = Field(..., ge=0, le=1)
    phone_mobile_valid: int = Field(..., ge=0, le=1)
    bank_months_count: int = Field(..., ge=-1)
    has_other_cards: int = Field(..., ge=0, le=1)
    proposed_credit_limit: float = Field(..., ge=0)
    foreign_request: int = Field(..., ge=0, le=1)
    source: str
    session_length_in_minutes: float = Field(..., ge=-1)
    device_os: str
    keep_alive_session: int = Field(..., ge=0, le=1)
    device_distinct_emails_8w: int = Field(..., ge=-1)
    device_fraud_count: int = Field(0, ge=0)

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "income": 0.9,
                "name_email_similarity": 0.17,
                "prev_address_months_count": -1,
                "current_address_months_count": 88,
                "customer_age": 50,
                "days_since_request": 0.02,
                "intended_balcon_amount": -0.84,
                "payment_type": "AA",
                "zip_count_4w": 769,
                "velocity_6h": 10650.77,
                "velocity_24h": 3134.32,
                "velocity_4w": 3863.65,
                "bank_branch_count_8w": 1,
                "date_of_birth_distinct_emails_4w": 6,
                "employment_status": "CA",
                "credit_risk_score": 185,
                "email_is_free": 0,
                "housing_status": "BA",
                "phone_home_valid": 1,
                "phone_mobile_valid": 0,
                "bank_months_count": 24,
                "has_other_cards": 0,
                "proposed_credit_limit": 500,
                "foreign_request": 0,
                "source": "INTERNET",
                "session_length_in_minutes": 3.89,
                "device_os": "windows",
                "keep_alive_session": 0,
                "device_distinct_emails_8w": 1,
                "device_fraud_count": 0,
            }
        }
    )


class Prediction(BaseModel):
    fraud_probability: float
    is_fraud: bool
    decision: str = Field(
        ..., description="'review' : envoyer en vérification manuelle, 'accept' sinon"
    )
    threshold: float
    model_version: str


class BatchRequest(BaseModel):
    applications: list[Application] = Field(..., min_length=1, max_length=1000)


class BatchPrediction(BaseModel):
    predictions: list[Prediction]


class ModelInfo(BaseModel):
    model_version: str
    mlflow_run_id: str | None
    threshold: float
    target_fpr: float
    train_months: list[int]
    input_features: list[str]
    valid_metrics: dict[str, float]
