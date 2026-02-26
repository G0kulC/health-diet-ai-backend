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
│   │   └── user.py                    ← SQLAlchemy User ORM model
│   │
│   ├── schemas/
│   │   ├── __init__.py
│   │   ├── user.py                    ← UserCreate, UserOut, Token, LoginRequest
│   │   └── recommendation.py          ← RecommendationRequest, RecommendationResponse, FoodItem
│   │
│   ├── routers/
│   │   ├── __init__.py
│   │   ├── auth.py                    ← POST /auth/register, POST /auth/login
│   │   ├── users.py                   ← GET /users/me
│   │   └── recommendations.py         ← POST /recommendations/ml  ← MAIN ENDPOINT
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
| GET | `/` | ❌ | Health check |
| GET | `/health` | ❌ | Model & dataset status |
| POST | `/auth/register` | ❌ | Register a new user |
| POST | `/auth/login` | ❌ | Login → JWT Bearer token |
| GET | `/users/me` | ✅ JWT | Current user profile |
| POST | `/recommendations/ml` | Optional | **ML-based diet recommendations** |
| GET | `/recommendations/obesity-levels` | ❌ | List all obesity classes |

---

## Example Request — POST /recommendations/ml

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

## Example Response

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
    "Overweight_Level_II": 0.05,
    "Obesity_Type_I": 0.02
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
  "total_foods_in_category": 142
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
