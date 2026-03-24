"""
Pydantic schemas for the ML recommendation endpoint.
"""
from typing import Dict, List, Optional

from pydantic import BaseModel, Field, field_validator


# ── Request ───────────────────────────────────────────────────────────────────

class RecommendationRequest(BaseModel):
    age: int = Field(..., ge=1, le=120, description="Age in years")
    height: float = Field(..., ge=0.5, le=3.0, description="Height in metres (e.g. 1.75)")
    weight: float = Field(..., ge=10.0, le=500.0, description="Weight in kilograms")
    gender: str = Field(default="Male", description="Male or Female")

    # Core risk factors
    family_history_with_overweight: str = Field(..., description="yes or no")
    favc: str = Field(default="no", description="Frequent high-caloric food consumption (yes/no)")
    caec: str = Field(default="Sometimes", description="Eating between meals: no/Sometimes/Frequently/Always")
    smoke: str = Field(default="no", description="Smoker (yes/no)")
    scc: str = Field(default="no", description="Calorie monitoring (yes/no)")
    calc: str = Field(default="no", description="Alcohol consumption: no/Sometimes/Frequently/Always")
    mtrans: str = Field(
        default="Public_Transportation",
        description="Transport mode: Automobile/Bike/Motorbike/Public_Transportation/Walking",
    )

    # Lifestyle metrics
    physical_activity: float = Field(..., ge=0, le=5, description="Physical activity frequency 0–5")
    water_intake: float = Field(..., ge=0, le=10, description="Daily water intake in litres")
    ncp: float = Field(default=3.0, ge=1, le=6, description="Number of main meals per day")
    faf: float = Field(default=1.0, ge=0, le=5, description="Physical activity frequency (FAF)")
    tue: float = Field(default=1.0, ge=0, le=5, description="Time using technology devices (hours/day)")
    ch2o: float = Field(default=2.0, ge=0, le=10, description="Water consumption (CH2O) in litres")

    # Pydantic v2 validators
    @field_validator("family_history_with_overweight", "favc", "smoke", "scc")
    @classmethod
    def must_be_yes_no(cls, v: str) -> str:
        if v.lower() not in ("yes", "no"):
            raise ValueError("Must be 'yes' or 'no'")
        return v.lower()

    @field_validator("gender")
    @classmethod
    def validate_gender(cls, v: str) -> str:
        if v not in ("Male", "Female"):
            raise ValueError("Gender must be 'Male' or 'Female'")
        return v

    model_config = {
        "json_schema_extra": {
            "example": {
                "age": 25,
                "height": 1.70,
                "weight": 85,
                "gender": "Male",
                "family_history_with_overweight": "yes",
                "favc": "yes",
                "caec": "Sometimes",
                "smoke": "no",
                "scc": "no",
                "calc": "no",
                "mtrans": "Public_Transportation",
                "physical_activity": 1,
                "water_intake": 2,
                "faf": 1.0,
                "tue": 1.0,
                "ncp": 3.0,
                "ch2o": 2.0,
            }
        }
    }


# ── Sub-response ──────────────────────────────────────────────────────────────

class FoodItem(BaseModel):
    food_name: str
    calories: float
    protein: float
    carbs: float
    fat: float
    sugar: Optional[float] = None
    sodium: Optional[float] = None


# ── Response ──────────────────────────────────────────────────────────────────

class RecommendationResponse(BaseModel):
    bmi: float
    bmi_category: str
    predicted_obesity_level: str
    confidence_score: float
    class_probabilities: Dict[str, float]
    recommended_foods: List[FoodItem]
    dietary_notes: str
    bmr: float                    # Basal Metabolic Rate (kcal/day)
    daily_calorie_target: int     # Adjusted target based on obesity level
    total_foods_filtered: int     # Foods matched by the dietary profile filter


# ── History ───────────────────────────────────────────────────────────────────

class HistoryItem(BaseModel):
    id: int
    age: int
    gender: str
    height: float
    weight: float
    bmi: float
    bmi_category: str
    predicted_obesity_level: str
    confidence_score: float
    bmr: float
    daily_calorie_target: int
    created_at: str

    model_config = {"from_attributes": True}


class HistoryResponse(BaseModel):
    total: int
    items: List[HistoryItem]
