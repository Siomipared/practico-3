from sqlalchemy import Column, Integer, String, Text, Float
from sqlalchemy.sql import func
from sqlalchemy import DateTime

from app.database import Base

STATUS_CLASIFICADA = "clasificada"
STATUS_PENDIENTE = "pendiente"


class Question(Base):
    __tablename__ = "questions"

    id = Column(Integer, primary_key=True, index=True)
    question = Column(Text, nullable=False)
    answer = Column(Text, nullable=False)

    category = Column(String(255), nullable=True)
    status = Column(String(20), nullable=False, default=STATUS_PENDIENTE)

    confidence = Column(Float, nullable=True)

    source = Column(String(255), nullable=True)
    classified_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())