"""
SQLAlchemy ORM model for storing per-user recommendation history.
"""
from sqlalchemy import Column, DateTime, Float, ForeignKey, Integer, String
from sqlalchemy.sql import func

from app.database import Base


class RecommendationHistory(Base):
    __tablename__ = "recommendation_history"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)

    # Key inputs
    age = Column(Integer, nullable=False)
    gender = Column(String, nullable=False)
    height = Column(Float, nullable=False)
    weight = Column(Float, nullable=False)

    # Key outputs
    bmi = Column(Float, nullable=False)
    bmi_category = Column(String, nullable=False)
    predicted_obesity_level = Column(String, nullable=False)
    confidence_score = Column(Float, nullable=False)
    bmr = Column(Float, nullable=False)
    daily_calorie_target = Column(Integer, nullable=False)

    created_at = Column(DateTime(timezone=True), server_default=func.now())
