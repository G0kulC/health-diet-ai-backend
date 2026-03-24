"""
AI-Based Personalized Health & Diet Recommendation System
FastAPI Backend — Main Entry Point
"""
import logging
import os
from contextlib import asynccontextmanager

import joblib
import pandas as pd
from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.core.config import settings
from app.database import Base, engine
from app.models import recommendation_history  # noqa: F401 — registers table with Base
from app.routers import auth, recommendations, users
from app.services.nutrition_service import normalize_columns

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ── Lifespan (startup / shutdown) ─────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("=" * 60)
    logger.info(f"  Starting {settings.APP_NAME}")
    logger.info("=" * 60)

    # Create DB tables
    try:
        Base.metadata.create_all(bind=engine)
        logger.info("[DB] Tables created / verified")
    except Exception as exc:
        logger.error(f"[DB] Could not connect to database: {exc}")

    # Load ML Model
    model_path = "ml_model/obesity_model.pkl"
    encoder_path = "ml_model/encoders.pkl"
    accuracy_path = "ml_model/accuracy.txt"

    if os.path.exists(model_path) and os.path.exists(encoder_path):
        app.state.obesity_model = joblib.load(model_path)
        app.state.encoders_bundle = joblib.load(encoder_path)
        logger.info("[ML] obesity_model.pkl loaded successfully")

        if os.path.exists(accuracy_path):
            with open(accuracy_path) as f:
                acc = f.read().strip()
            logger.info(f"[ML] Model accuracy (test set): {float(acc) * 100:.2f}%")
    else:
        app.state.obesity_model = None
        app.state.encoders_bundle = None
        logger.warning(
            "[ML] Model files not found — run: python train_model.py"
        )

    # Load Nutrition Dataset
    nutrition_path = "datasets/nutrition.csv"
    if os.path.exists(nutrition_path):
        raw_df = pd.read_csv(nutrition_path)
        app.state.nutrition_df = normalize_columns(raw_df)
        logger.info(
            f"[Nutrition] Loaded {len(app.state.nutrition_df)} food items from {nutrition_path}"
        )
    else:
        app.state.nutrition_df = pd.DataFrame()
        logger.warning(
            "[Nutrition] datasets/nutrition.csv not found — download from Kaggle."
        )

    logger.info("[App] Startup complete.  Swagger → http://localhost:8000/docs")
    logger.info("=" * 60)

    yield  # ← Server runs here

    logger.info("[App] Shutting down…")


# ── App Factory ───────────────────────────────────────────────────────────────
app = FastAPI(
    title=settings.APP_NAME,
    description="""
## AI-Based Personalized Health & Diet Recommendation System

### How it works
1. Submit your health metrics (age, height, weight, lifestyle factors)
2. The ML model (RandomForestClassifier) predicts your **obesity level**
3. The system filters a real **nutrition dataset** based on your predicted level
4. You receive **top-10 personalised food recommendations** with full macro details

### Dataset Sources
- [Obesity Level Prediction](https://www.kaggle.com/datasets/fatemehmehrparvar/obesity-levels)
- [Nutrition Details](https://www.kaggle.com/datasets/niharika41298/nutrition-details-for-most-common-foods)

### Authentication
Register → Login → use Bearer token for protected endpoints.
    """,
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# ── CORS ──────────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Restrict in production!
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Global Exception Handler ──────────────────────────────────────────────────
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.exception(f"Unhandled exception on {request.url}: {exc}")
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "An internal server error occurred.", "error": str(exc)},
    )


# ── Routers ───────────────────────────────────────────────────────────────────
app.include_router(auth.router)
app.include_router(users.router)
app.include_router(recommendations.router)


# ── Health Endpoints ──────────────────────────────────────────────────────────
@app.get("/", tags=["Health"])
def root():
    return {
        "status": "ok",
        "app": settings.APP_NAME,
        "version": "1.0.0",
        "docs": "/docs",
    }


@app.get("/health", tags=["Health"])
def health_check(request: Request):
    model_loaded = request.app.state.obesity_model is not None
    nutrition_loaded = (
        request.app.state.nutrition_df is not None
        and not request.app.state.nutrition_df.empty
    )
    return {
        "status": "healthy" if (model_loaded and nutrition_loaded) else "degraded",
        "ml_model_loaded": model_loaded,
        "nutrition_dataset_loaded": nutrition_loaded,
        "nutrition_food_count": (
            len(request.app.state.nutrition_df) if nutrition_loaded else 0
        ),
    }
