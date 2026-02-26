"""
ML Service — Feature encoding, RandomForest prediction, BMI classification,
and per-obesity-level dietary profiles with weighted scoring formulas.
"""
import logging
from typing import Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── Obesity level → dietary profile ──────────────────────────────────────────
#
# Each profile defines:
#   filter   : pandas boolean mask — base quality gate (min/max calories, macro bounds)
#   score_fn : per-obesity scoring formula → higher score = better recommendation
#   notes    : human-readable dietary advice returned in the API response
#
# Scoring design principle:
#   - Protein is always rewarded (it's the most satiating, tissue-building macro)
#   - Sugar and sodium are always penalised
#   - Calories are rewarded for underweight, penalised for obesity
#   - Fat coefficient flips sign: positive for underweight, negative for obesity
#
OBESITY_DIET_PROFILE = {

    "Insufficient_Weight": {
        # Goal: maximise calorie + protein density; healthy fats welcome
        "filter": lambda df: df[
            (df["Calories"] >= 200) & (df["Protein"] >= 8) & (df["Fat"] <= 60)
        ],
        "score_fn": lambda df: (
            df["Protein"]      * 2.5     # protein density is king for bulking
            + df["Calories"]   * 0.30    # reward calorie density
            + df["Fat"]        * 0.40    # healthy fats are fine
            - df["Sugar"]      * 0.60    # penalise excess sugar
            - df["Sodium"]     * 0.002   # light sodium penalty (mg scale)
        ),
        "notes": (
            "Focus on calorie-dense, protein-rich whole foods. "
            "Include healthy fats (nuts, avocado, olive oil). "
            "Aim for 4–5 balanced meals per day combined with strength training."
        ),
    },

    "Normal_Weight": {
        # Goal: balance macros — moderate calories, high protein, moderate fat
        "filter": lambda df: df[
            (df["Calories"] >= 100) & (df["Calories"] <= 550)
            & (df["Protein"] >= 5) & (df["Fat"] <= 35)
        ],
        "score_fn": lambda df: (
            df["Protein"]      * 2.0
            - df["Sugar"]      * 1.0
            - df["Fat"]        * 0.20    # mild fat penalty — moderate is fine
            - df["Sodium"]     * 0.002
        ),
        "notes": (
            "Maintain balance with whole, minimally processed foods. "
            "Prioritise lean proteins, complex carbs, and plenty of vegetables. "
            "Stay hydrated and keep an active lifestyle."
        ),
    },

    "Overweight_Level_I": {
        # Goal: calorie restriction + protein preservation; cut fat & sugar
        "filter": lambda df: df[
            (df["Calories"] >= 80) & (df["Calories"] <= 400)
            & (df["Protein"] >= 5) & (df["Fat"] <= 20)
        ],
        "score_fn": lambda df: (
            df["Protein"]      * 2.5
            - df["Calories"]   * 0.10    # penalise higher calories
            - df["Fat"]        * 0.60
            - df["Sugar"]      * 1.0
            - df["Sodium"]     * 0.002
        ),
        "notes": (
            "Reduce calorie and fat intake gradually. "
            "Choose grilled, steamed, or baked lean proteins and vegetables. "
            "Limit refined carbohydrates and sugary drinks."
        ),
    },

    "Overweight_Level_II": {
        "filter": lambda df: df[
            (df["Calories"] >= 60) & (df["Calories"] <= 350)
            & (df["Protein"] >= 5) & (df["Fat"] <= 15)
        ],
        "score_fn": lambda df: (
            df["Protein"]      * 3.0
            - df["Calories"]   * 0.15
            - df["Fat"]        * 0.80
            - df["Sugar"]      * 1.20
            - df["Sodium"]     * 0.003
        ),
        "notes": (
            "Follow a reduced-calorie diet rich in fibre and lean protein. "
            "Increase physical activity to at least 150 min/week. "
            "Avoid processed and high-fat foods."
        ),
    },

    "Obesity_Type_I": {
        "filter": lambda df: df[
            (df["Calories"] >= 50) & (df["Calories"] <= 300)
            & (df["Protein"] >= 8) & (df["Fat"] <= 12)
        ],
        "score_fn": lambda df: (
            df["Protein"]      * 3.5
            - df["Calories"]   * 0.20
            - df["Fat"]        * 1.00
            - df["Sugar"]      * 1.50
            - df["Sodium"]     * 0.004
        ),
        "notes": (
            "A structured low-calorie, high-protein diet is essential. "
            "Consult a registered dietitian. Prioritise leafy greens, lean "
            "meats, and fibre-rich foods. Avoid processed carbs and alcohol."
        ),
    },

    "Obesity_Type_II": {
        "filter": lambda df: df[
            (df["Calories"] >= 50) & (df["Calories"] <= 280)
            & (df["Protein"] >= 8) & (df["Fat"] <= 10)
        ],
        "score_fn": lambda df: (
            df["Protein"]      * 4.0
            - df["Calories"]   * 0.25
            - df["Fat"]        * 1.20
            - df["Sugar"]      * 1.80
            - df["Sodium"]     * 0.005
        ),
        "notes": (
            "Medical dietary supervision is strongly advised. "
            "Follow a very-low-calorie plan with adequate protein to preserve muscle. "
            "Limit sodium, sugar, and saturated fats."
        ),
    },

    "Obesity_Type_III": {
        "filter": lambda df: df[
            (df["Calories"] >= 50) & (df["Calories"] <= 250)
            & (df["Protein"] >= 8) & (df["Fat"] <= 8)
        ],
        "score_fn": lambda df: (
            df["Protein"]      * 5.0
            - df["Calories"]   * 0.30
            - df["Fat"]        * 1.50
            - df["Sugar"]      * 2.00
            - df["Sodium"]     * 0.006
        ),
        "notes": (
            "Severe obesity requires immediate medical consultation. "
            "Only follow dietary changes under physician supervision. "
            "Focus on very lean proteins, vegetables, and hydration."
        ),
    },
}


# ── BMI Classification ────────────────────────────────────────────────────────

def classify_bmi(bmi: float) -> str:
    if bmi < 18.5:
        return "Underweight"
    elif bmi < 25.0:
        return "Normal"
    elif bmi < 30.0:
        return "Overweight"
    elif bmi < 35.0:
        return "Obese Class I"
    elif bmi < 40.0:
        return "Obese Class II"
    else:
        return "Obese Class III"


# ── Feature Engineering ───────────────────────────────────────────────────────

def build_input_dataframe(
    request_data: dict, feature_cols: list, encoders: dict
) -> pd.DataFrame:
    """
    Build a single-row DataFrame matching the training feature schema.
    Maps user-facing request fields to the model's expected columns.
    """
    height = request_data["height"]
    weight = request_data["weight"]
    bmi = weight / (height ** 2)

    raw = {
        "Gender": request_data.get("gender", "Male"),
        "Age": float(request_data["age"]),
        "Height": float(height),
        "Weight": float(weight),
        "family_history_with_overweight": request_data["family_history_with_overweight"],
        "FAVC": request_data.get("favc", "no"),
        "FCVC": 2.0,
        "NCP": float(request_data.get("ncp", 3.0)),
        "CAEC": request_data.get("caec", "Sometimes"),
        "SMOKE": request_data.get("smoke", "no"),
        "CH2O": float(
            request_data.get("ch2o", request_data.get("water_intake", 2.0))
        ),
        "SCC": request_data.get("scc", "no"),
        "FAF": float(
            request_data.get("faf", request_data.get("physical_activity", 1.0))
        ),
        "TUE": float(request_data.get("tue", 1.0)),
        "CALC": request_data.get("calc", "no"),
        "MTRANS": request_data.get("mtrans", "Public_Transportation"),
        "BMI": bmi,
    }

    # Encode categoricals using pre-trained LabelEncoders
    categorical_fields = [
        "Gender", "family_history_with_overweight", "FAVC",
        "CAEC", "SMOKE", "SCC", "CALC", "MTRANS",
    ]
    for field in categorical_fields:
        if field in encoders and field in raw:
            le = encoders[field]
            val = str(raw[field])
            if val in le.classes_:
                raw[field] = int(le.transform([val])[0])
            else:
                logger.warning(f"Unseen label '{val}' for '{field}', defaulting to 0")
                raw[field] = 0

    row = {col: raw.get(col, 0.0) for col in feature_cols}
    return pd.DataFrame([row])


# ── Prediction ────────────────────────────────────────────────────────────────

def predict_obesity(
    model,
    encoders: dict,
    feature_cols: list,
    request_data: dict,
) -> Tuple[str, float, dict]:
    """
    Run inference through the loaded RandomForestClassifier.

    Returns:
        (predicted_label, confidence_score, class_probabilities_dict)
    """
    input_df = build_input_dataframe(request_data, feature_cols, encoders)

    pred_encoded = model.predict(input_df)[0]
    proba = model.predict_proba(input_df)[0]

    le_target = encoders["NObeyesdad"]
    predicted_label: str = le_target.inverse_transform([pred_encoded])[0]
    confidence: float = float(np.max(proba))

    class_probs = {
        label: round(float(prob), 4)
        for label, prob in zip(le_target.classes_, proba)
    }

    return predicted_label, confidence, class_probs
