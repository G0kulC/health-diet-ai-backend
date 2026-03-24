# AI-Based Personalized Health & Diet Recommendation System

A **production-ready FastAPI backend** that uses a trained **RandomForestClassifier** to predict a user's obesity level and dynamically filters a real **Nutrition CSV dataset** to return personalised food recommendations.

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| API | FastAPI + Uvicorn |
| ML | scikit-learn (RandomForestClassifier) |
| Data | pandas (in-memory nutrition DataFrame) |
| Auth DB | PostgreSQL + SQLAlchemy |
| Auth | JWT (python-jose) + bcrypt (passlib) |
| Config | pydantic-settings (.env) |

---

## Project Structure

```
system-backend/
│
├── app/
│   ├── __init__.py
│   ├── main.py                        ← FastAPI app, lifespan, CORS, routers
│   ├── database.py                    ← SQLAlchemy engine + session + get_db()
│   │
│   ├── core/
│   │   ├── __init__.py
│   │   ├── config.py                  ← Pydantic settings (reads .env)
│   │   ├── security.py                ← JWT create/decode, bcrypt hash/verify
│   │   └── dependencies.py            ← Reusable FastAPI Depends (get_current_user)
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   ├── user.py                    ← SQLAlchemy User ORM model
│   │   └── recommendation_history.py  ← RecommendationHistory ORM model (per-user history)
│   │
│   ├── schemas/
│   │   ├── __init__.py
│   │   ├── user.py                    ← UserCreate, UserOut, Token, LoginRequest
│   │   └── recommendation.py          ← RecommendationRequest, RecommendationResponse, FoodItem, HistoryItem, HistoryResponse
│   │
│   ├── routers/
│   │   ├── __init__.py
│   │   ├── auth.py                    ← POST /auth/register, POST /auth/login
│   │   ├── users.py                   ← GET /users/me
│   │   └── recommendations.py         ← POST /recommendations/ml, GET /recommendations/history  ← MAIN ENDPOINTS
│   │
│   └── services/
│       ├── __init__.py
│       ├── ml_service.py              ← Feature encoding, RF prediction, BMI classify
│       └── nutrition_service.py       ← DataFrame filtering, food ranking, column normalisation
│
├── ml_model/                          ← Auto-created by train_model.py
│   ├── obesity_model.pkl              ← Trained RandomForestClassifier
│   ├── encoders.pkl                   ← LabelEncoders + feature_cols list
│   └── accuracy.txt                   ← Test set accuracy (displayed at startup)
│
├── datasets/                          ← Place Kaggle CSVs here
│   ├── obesity.csv                    ← Kaggle: fatemehmehrparvar/obesity-levels
│   └── nutrition.csv                  ← Kaggle: niharika41298/nutrition-details-for-most-common-foods
│
├── train_model.py                     ← Run once: trains + saves model & encoders
├── requirements.txt                   ← All pip dependencies
├── .env.example                       ← Environment variable template
└── README.md
```

---

## Setup Instructions

### 1. Clone & install dependencies

```bash
git clone <repo>
cd system-backend
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS/Linux
pip install -r requirements.txt
```

### 2. Download Kaggle Datasets

**Dataset 1 — Obesity Level Prediction**  
URL: https://www.kaggle.com/datasets/fatemehmehrparvar/obesity-levels  
Save as: `datasets/obesity.csv`

**Dataset 2 — Food Nutrition Values**  
URL: https://www.kaggle.com/datasets/niharika41298/nutrition-details-for-most-common-foods  
Save as: `datasets/nutrition.csv`

### 3. Configure environment

```bash
copy .env.example .env        # Windows
# cp .env.example .env        # macOS/Linux
```

Edit `.env` and set:
- `DATABASE_URL` — your PostgreSQL connection string
- `SECRET_KEY` — generate with: `python -c "import secrets; print(secrets.token_hex(32))"`

### 4. Set up PostgreSQL

```sql
CREATE DATABASE health_diet_db;
```

### 5. Train the ML model

```bash
python train_model.py
```

Output:
- Dataset shape & class distribution
- Accuracy, Classification Report, Confusion Matrix
- Top 10 Feature Importances
- `ml_model/obesity_model.pkl` and `ml_model/encoders.pkl`

### 6. Run the API server

```bash
uvicorn app.main:app --reload --port 8000
```

---

## API Endpoints

| Method | Path | Auth | Description |
|--------|------|------|-------------|
| GET | `/` | No | App status & info |
| GET | `/health` | No | ML model & dataset status |
| POST | `/auth/register` | No | Register a new user |
| POST | `/auth/login` | No | Login → JWT Bearer token |
| GET | `/users/me` | Required | Current user profile |
| POST | `/recommendations/ml` | Optional | **ML-based diet recommendations** — saves to history if token provided |
| GET | `/recommendations/history` | Required | Paginated recommendation history for current user (`?skip=0&limit=20`) |
| GET | `/recommendations/obesity-levels` | No | List all 7 obesity classes the model can predict |

---

## Example Requests & Responses

### POST /recommendations/ml (guest)

```bash
curl -X POST http://localhost:8000/recommendations/ml \
  -H "Content-Type: application/json" \
  -d '{
    "age": 25,
    "height": 1.70,
    "weight": 85,
    "gender": "Male",
    "family_history_with_overweight": "yes",
    "physical_activity": 1,
    "water_intake": 2
  }'
```

```json
{
  "bmi": 29.41,
  "bmi_category": "Overweight",
  "predicted_obesity_level": "Overweight_Level_I",
  "confidence_score": 0.87,
  "class_probabilities": {
    "Insufficient_Weight": 0.01,
    "Normal_Weight": 0.05,
    "Overweight_Level_I": 0.87,
    "Overweight_Level_II": 0.04,
    "Obesity_Type_I": 0.02,
    "Obesity_Type_II": 0.01,
    "Obesity_Type_III": 0.00
  },
  "recommended_foods": [
    {
      "food_name": "Grilled Chicken Breast",
      "calories": 165.0,
      "protein": 31.0,
      "carbs": 0.0,
      "fat": 3.6,
      "sugar": 0.0,
      "sodium": 74.0
    }
  ],
  "dietary_notes": "Low-calorie, low-fat foods to support gradual weight reduction.",
  "bmr": 1923.5,
  "daily_calorie_target": 2501,
  "total_foods_filtered": 142
}
```

### POST /recommendations/ml (authenticated — saves to history)

```bash
curl -X POST http://localhost:8000/recommendations/ml \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer <token>" \
  -d '{ ... same body ... }'
```

### GET /recommendations/history

```bash
curl http://localhost:8000/recommendations/history \
  -H "Authorization: Bearer <token>"
```

```json
{
  "total": 3,
  "items": [
    {
      "id": 3,
      "age": 25,
      "gender": "Male",
      "height": 1.70,
      "weight": 85,
      "bmi": 29.41,
      "bmi_category": "Overweight",
      "predicted_obesity_level": "Overweight_Level_I",
      "confidence_score": 0.87,
      "bmr": 1923.5,
      "daily_calorie_target": 2501,
      "created_at": "2026-03-25T10:32:00+00:00"
    }
  ]
}
```

---

## Swagger UI

Open **http://localhost:8000/docs** after starting the server.

---

## Key Design Decisions

- The ML model is loaded **once at startup** via FastAPI's `lifespan` event and stored in `app.state`.
- The nutrition CSV is held **in-memory** as a pandas DataFrame — no additional database needed.
- All food recommendations are **derived dynamically** from the ML prediction + dataset filtering. No hardcoded food lists.
- Authentication is **optional** on the ML endpoint — supports both authenticated and guest access.
- When a valid Bearer token is provided on `POST /recommendations/ml`, the result is **automatically saved** to the `recommendation_history` table.
- `GET /recommendations/history` returns results **newest first** with `skip`/`limit` pagination. The history table is created automatically on startup via `Base.metadata.create_all()`.
