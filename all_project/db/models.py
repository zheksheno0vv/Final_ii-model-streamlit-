from fastapi import FastAPI
from sqlalchemy.orm import Mapped, mapped_column,relationship
from all_project.db.database import Base
from sqlalchemy import Integer, Text, String, DateTime, Float, Enum
from typing import Optional, List
from enum import Enum as PyEnum
from datetime import datetime, time


# Тип модели (чтобы можно было различать)
class Status_type(str, PyEnum):
    AUDIO = "audio"
    IMAGE = "image"
    TEXT = "text"


class Module(Base):
    """
    Общая таблица для хранения предсказаний любых моделей.
    """
    __tablename__ = "modules"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    model_name: Mapped[str] = mapped_column(String, nullable=False)      # gtzan, urban, new, etc.
    status: Mapped[Status_type] = mapped_column(Enum(Status_type), default=Status_type.AUDIO)  # audio/image/text
    input_path: Mapped[str] = mapped_column(String, nullable=True)       # путь к файлу (для audio/image)
    input_text: Mapped[str] = mapped_column(String, nullable=True)       # текст (для text моделей)
    prediction: Mapped[str] = mapped_column(String, nullable=False)      # метка/результат
    confidence: Mapped[float] = mapped_column(Float, nullable=True)        # вероятность
    date: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow())
