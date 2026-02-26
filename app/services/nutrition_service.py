"""
Nutrition Service — column normalisation, data-quality cleaning,
weighted scoring, and food ranking.
"""
import logging
import re
from typing import List, Tuple

import pandas as pd

from app.services.ml_service import OBESITY_DIET_PROFILE

logger = logging.getLogger(__name__)

# ── Canonical column name → accepted alias list ───────────────────────────────
COLUMN_ALIASES = {
    "food_name": ["Food", "food_name", "Name", "name", "Item", "item", "FoodItem", "food item"],
    "Calories": ["Calories", "calories", "Energy", "energy", "Caloric Value", "caloric_value"],
    "Protein": ["Protein", "protein", "Proteins"],
    "Carbohydrates": [
        "Carbohydrates", "carbohydrates", "Carbs", "carbs",
        "Total Carbohydrate", "Carbohydrate",
    ],
    "Fat": ["Fat", "fat", "Total Fat", "total_fat", "Fats"],
    "Sugar": ["Sugar", "sugar", "Sugars", "Total Sugars"],
    "Sodium": ["Sodium", "sodium"],
}

# ── Junk / non-food keyword blocklist ─────────────────────────────────────────
# Any food whose name contains one of these strings will be dropped globally.
# The list is intentionally broad to catch dataset noise.
_JUNK_PATTERN = re.compile(
    r"\b("
    r"ice cream|soda|cola|candy|gummy|gum|lollipop|jelly bean|marshmallow|"
    r"chips|cookie|cookies|cake|cupcake|donut|doughnut|pastry|"
    r"alcohol|beer|wine|whiskey|vodka|liquor|spirit|rum|gin|brandy|"
    r"energy drink|sport drink|kool-aid|fruit punch|slushy|slushie|"
    r"pot.?pie|hot dog|spam|bologna|salami|pepperoni|"
    r"pork sausage|vienna sausage|corn dog|"
    r"margarine|shortening|lard|"
    r"flour$|plain flour|white flour|"           # raw flour — not a food
    r"gelatin|jello|pudding mix|"
    r"powder\s+(mix|drink)|instant\s+drink|"
    r"coffee whitener|non-dairy creamer"
    r")\b",
    re.IGNORECASE,
)

# ── Ambiguous / low-quality name patterns ─────────────────────────────────────
# Names that start with parentheses, numbers, or single words like "flour"
# are likely dataset noise (e.g. "(1/2 cup ice cream)", "1 tbsp butter").
_NOISE_PATTERN = re.compile(r"^\s*[\(\d]", re.IGNORECASE)


def _clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply aggressive data-quality filtering so downstream scoring
    only operates on real, nutrient-dense whole foods.

    Steps:
      1. Drop rows with null core macros
      2. Drop zero/near-zero calorie entries (beverages, water, black coffee)
      3. Drop rows with essentially no protein (juices, pure sugars)
      4. Drop names shorter than 4 chars (likely dataset artifacts)
      5. Drop names starting with '(' or a digit (serving-size annotations)
      6. Drop entries matching the junk/noise keyword blocklist
      7. Fill remaining Sugar / Sodium nulls with 0
    """
    before = len(df)

    # 1. Drop null core macros
    df = df.dropna(subset=["Calories", "Protein", "Carbohydrates", "Fat"])

    # 2. Zero / near-zero calories
    df = df[df["Calories"] > 50]

    # 3. Essentially no protein
    df = df[df["Protein"] > 2]

    # 4. Too-short names
    df = df[df["food_name"].str.len() > 4]

    # 5. Names starting with '(' or digit (serving-size fragments)
    df = df[~df["food_name"].str.match(_NOISE_PATTERN)]

    # 6. Keyword blocklist (regex=False would miss alternation so use regex=True)
    df = df[~df["food_name"].str.contains(_JUNK_PATTERN.pattern, regex=True, na=False, flags=re.IGNORECASE)]

    # 7. Fill Sugar / Sodium nulls with 0 → no null fields in responses
    df["Sugar"] = df["Sugar"].fillna(0)
    df["Sodium"] = df["Sodium"].fillna(0)

    after = len(df)
    logger.info(
        f"[Nutrition] Data-quality filter: {before} → {after} rows "
        f"({before - after} removed as noise/junk)"
    )
    return df.reset_index(drop=True)


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Step 1 — Rename dataset columns to the unified canonical schema.
    Step 2 — Apply global data-quality cleaning.
    """
    # ── Rename ────────────────────────────────────────────────────────────────
    rename_map: dict = {}
    for canonical, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in df.columns:
                rename_map[alias] = canonical
                break

    df = df.rename(columns=rename_map)

    # ── Ensure required numeric columns exist ─────────────────────────────────
    for col in ["Calories", "Protein", "Carbohydrates", "Fat"]:
        if col not in df.columns:
            logger.warning(f"Column '{col}' not found in nutrition dataset. Filling with 0.")
            df[col] = 0.0

    # ── Ensure food_name exists ───────────────────────────────────────────────
    if "food_name" not in df.columns:
        df["food_name"] = df.index.astype(str)

    # ── Optional columns ──────────────────────────────────────────────────────
    for col in ["Sugar", "Sodium"]:
        if col not in df.columns:
            df[col] = 0.0

    # ── Cast numerics ─────────────────────────────────────────────────────────
    for col in ["Calories", "Protein", "Carbohydrates", "Fat", "Sugar", "Sodium"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # ── Global data-quality clean ─────────────────────────────────────────────
    df = _clean_dataset(df)

    return df


def get_food_recommendations(
    nutrition_df: pd.DataFrame,
    obesity_level: str,
    top_n: int = 10,
) -> Tuple[List[dict], str, int]:
    """
    Filter the cleaned dataset using the obesity-level profile gate,
    apply the weighted scoring formula, and return the top-N ranked foods.

    Scoring formula (per level, defined in ml_service.OBESITY_DIET_PROFILE):
        e.g. Insufficient_Weight:
            score = protein×2.5 + calories×0.30 + fat×0.40 − sugar×0.60 − sodium×0.002

    Returns:
        (food_list, dietary_notes, total_matched_by_filter)
    """
    profile = OBESITY_DIET_PROFILE.get(obesity_level)
    if profile is None:
        logger.warning(f"Unknown obesity level '{obesity_level}', defaulting to Normal_Weight")
        profile = OBESITY_DIET_PROFILE["Normal_Weight"]

    # ── Apply diet-level gate filter ──────────────────────────────────────────
    try:
        filtered = profile["filter"](nutrition_df).copy()
    except KeyError as exc:
        logger.error(f"Missing column during filtering: {exc}")
        filtered = nutrition_df.copy()

    total_matched = len(filtered)
    logger.info(f"Obesity level: {obesity_level} | Matched foods before scoring: {total_matched}")

    # ── Fallback: widen if filter too strict ──────────────────────────────────
    if len(filtered) < top_n:
        logger.warning(
            f"Only {len(filtered)} foods passed the '{obesity_level}' gate filter. "
            "Widening to full cleaned dataset."
        )
        filtered = nutrition_df.copy()
        total_matched = len(filtered)

    # ── Apply weighted scoring formula ────────────────────────────────────────
    try:
        filtered["_score"] = profile["score_fn"](filtered)
    except Exception as exc:
        logger.error(f"Scoring formula failed: {exc}. Falling back to Calories sort.")
        filtered["_score"] = filtered["Calories"]

    # Sort by score (highest = best recommendation)
    filtered = filtered.sort_values("_score", ascending=False)

    top_foods = filtered.head(top_n)

    # ── Build response list ───────────────────────────────────────────────────
    food_list: List[dict] = []
    for _, row in top_foods.iterrows():
        food_list.append(
            {
                "food_name": str(row.get("food_name", "Unknown")),
                "calories": round(float(row.get("Calories", 0)), 2),
                "protein": round(float(row.get("Protein", 0)), 2),
                "carbs": round(float(row.get("Carbohydrates", 0)), 2),
                "fat": round(float(row.get("Fat", 0)), 2),
                "sugar": round(float(row.get("Sugar", 0)), 2),
                "sodium": round(float(row.get("Sodium", 0)), 2),
            }
        )

    return food_list, profile["notes"], total_matched
