"""
Recommendations Router — POST /recommendations/ml  (MAIN ENDPOINT)

Flow:
  1. Validate request payload (RecommendationRequest)
  2. Load ML model + encoders from app.state
  3. Calculate BMI + BMR + daily calorie target
  4. Predict obesity level via RandomForestClassifier
  5. Filter nutrition DataFrame using the dietary profile for that level
  6. Return top-10 food recommendations with full macro details
"""
import logging
import math
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from app.core.dependencies import get_current_user, get_db
from app.core.security import decode_token
from app.models.recommendation_history import RecommendationHistory
from app.schemas.recommendation import (
    HistoryResponse,
    RecommendationRequest,
    RecommendationResponse,
)
from app.services.ml_service import classify_bmi, predict_obesity
from app.services.nutrition_service import get_food_recommendations

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/recommendations", tags=["Recommendations"])

# Optional bearer — auth not required; supports both guest and authenticated modes
bearer_optional = HTTPBearer(auto_error=False)

# Calorie multiplier per obesity level (relative to BMR)
# Insufficient_Weight → surplus; Normal → maintenance; Overweight/Obese → deficit
_CALORIE_MULTIPLIER = {
    "Insufficient_Weight": 1.75,   # aggressive bulk
    "Normal_Weight": 1.55,         # active maintenance
    "Overweight_Level_I": 1.30,    # mild deficit
    "Overweight_Level_II": 1.20,   # moderate deficit
    "Obesity_Type_I": 1.10,        # controlled deficit
    "Obesity_Type_II": 1.05,       # supervised deficit
    "Obesity_Type_III": 1.00,      # strict supervised
}


def _calculate_bmr(gender: str, weight: float, height_m: float, age: int) -> float:
    """
    Harris-Benedict BMR formula (revised Mifflin-St Jeor):
        Male  : 10 × weight(kg) + 6.25 × height(cm) − 5 × age + 5
        Female: 10 × weight(kg) + 6.25 × height(cm) − 5 × age − 161
    """
    height_cm = height_m * 100
    bmr = 10 * weight + 6.25 * height_cm - 5 * age
    bmr += 5 if gender.lower() == "male" else -161
    return round(bmr, 1)


def _daily_calorie_target(bmr: float, obesity_level: str) -> int:
    """Scale BMR by the level-specific activity/deficit multiplier."""
    multiplier = _CALORIE_MULTIPLIER.get(obesity_level, 1.3)
    return math.ceil(bmr * multiplier)


def _load_state(request: Request):
    """Extract ML artifacts from app.state; raise 503 if not ready."""
    model = getattr(request.app.state, "obesity_model", None)
    encoders_bundle = getattr(request.app.state, "encoders_bundle", None)
    nutrition_df = getattr(request.app.state, "nutrition_df", None)

    if model is None or encoders_bundle is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "ML model not loaded. "
                "Run: python train_model.py  then restart the server."
            ),
        )
    if nutrition_df is None or nutrition_df.empty:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Nutrition dataset not loaded. Place datasets/nutrition.csv and restart.",
        )
    return model, encoders_bundle, nutrition_df


@router.post(
    "/ml",
    response_model=RecommendationResponse,
    summary="ML-based personalized diet recommendation",
)
async def get_ml_recommendation(
    payload: RecommendationRequest,
    request: Request,
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_optional),
    db: Session = Depends(get_db),
):
    """
    **ML-Based Personalized Health & Diet Recommendation**

    Submit health metrics → get obesity prediction + personalised food list,
    BMR, and daily calorie target.

    Authentication is optional — pass a Bearer token to save this result to your history.
    """
    model, encoders_bundle, nutrition_df = _load_state(request)

    encoders = encoders_bundle["encoders"]
    feature_cols = encoders_bundle["feature_cols"]

    # ── BMI ───────────────────────────────────────────────────────────────────
    bmi = round(payload.weight / (payload.height ** 2), 2)
    bmi_category = classify_bmi(bmi)
    logger.info(f"BMI={bmi} ({bmi_category})")

    # ── BMR + Daily calorie target (pre-prediction estimate) ──────────────────
    # We calculate after prediction so we can use the predicted level as multiplier
    # — but we need BMR first (independent of obesity level).
    bmr = _calculate_bmr(payload.gender, payload.weight, payload.height, payload.age)

    # ── Obesity prediction ────────────────────────────────────────────────────
    try:
        predicted_level, confidence, class_probs = predict_obesity(
            model=model,
            encoders=encoders,
            feature_cols=feature_cols,
            request_data=payload.model_dump(),
        )
    except Exception as exc:
        logger.exception(f"Prediction error: {exc}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}")

    logger.info(f"Predicted: {predicted_level} (confidence={confidence:.2f})")

    calorie_target = _daily_calorie_target(bmr, predicted_level)

    # ── Nutrition filtering ───────────────────────────────────────────────────
    try:
        food_list, dietary_notes, total_matched = get_food_recommendations(
            nutrition_df=nutrition_df,
            obesity_level=predicted_level,
            top_n=10,
        )
    except Exception as exc:
        logger.exception(f"Nutrition filtering error: {exc}")
        raise HTTPException(status_code=500, detail=f"Food recommendation failed: {exc}")

    # ── Save history if user is authenticated ─────────────────────────────────
    if credentials is not None:
        try:
            from app.models.user import User
            token_payload = decode_token(credentials.credentials)
            if token_payload:
                user_id = token_payload.get("sub")
                if user_id:
                    user = db.query(User).filter(User.id == int(user_id), User.is_active == True).first()
                    if user:
                        db.add(RecommendationHistory(
                            user_id=user.id,
                            age=payload.age,
                            gender=payload.gender,
                            height=payload.height,
                            weight=payload.weight,
                            bmi=bmi,
                            bmi_category=bmi_category,
                            predicted_obesity_level=predicted_level,
                            confidence_score=round(confidence, 4),
                            bmr=bmr,
                            daily_calorie_target=calorie_target,
                        ))
                        db.commit()
                        logger.info(f"History saved for user_id={user.id}")
        except Exception as exc:
            logger.warning(f"Could not save recommendation history: {exc}")

    return RecommendationResponse(
        bmi=bmi,
        bmi_category=bmi_category,
        predicted_obesity_level=predicted_level,
        confidence_score=round(confidence, 4),
        class_probabilities=class_probs,
        recommended_foods=food_list,
        dietary_notes=dietary_notes,
        bmr=bmr,
        daily_calorie_target=calorie_target,
        total_foods_filtered=total_matched,
    )


@router.get("/history", response_model=HistoryResponse, summary="Get current user's recommendation history")
def get_history(
    skip: int = 0,
    limit: int = 20,
    db: Session = Depends(get_db),
    current_user=Depends(get_current_user),
):
    """Returns the authenticated user's past recommendation results, newest first."""
    query = (
        db.query(RecommendationHistory)
        .filter(RecommendationHistory.user_id == current_user.id)
        .order_by(RecommendationHistory.created_at.desc())
    )
    total = query.count()
    items = query.offset(skip).limit(limit).all()

    return HistoryResponse(
        total=total,
        items=[
            {
                **{c.name: getattr(row, c.name) for c in row.__table__.columns if c.name != "created_at"},
                "created_at": row.created_at.isoformat() if row.created_at else None,
            }
            for row in items
        ],
    )


@router.get("/obesity-levels", summary="List all predictable obesity levels")
def list_obesity_levels():
    """Returns all class labels the ML model can predict."""
    return {
        "obesity_levels": [
            "Insufficient_Weight",
            "Normal_Weight",
            "Overweight_Level_I",
            "Overweight_Level_II",
            "Obesity_Type_I",
            "Obesity_Type_II",
            "Obesity_Type_III",
        ]
    }
