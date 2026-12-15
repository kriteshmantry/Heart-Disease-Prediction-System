"""Database connection and the `predictions` table (SQLAlchemy 2.0 ORM)."""
import os
from datetime import datetime

from dotenv import load_dotenv
from sqlalchemy import CheckConstraint, DateTime, Float, Integer, String, create_engine, func
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

load_dotenv()

# Falls back to a local SQLite file so the project runs without Postgres.
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///hdp.db")

engine = create_engine(DATABASE_URL, pool_pre_ping=True)

def public() -> bool:
    """Public deployments set HDP_PUBLIC=1: nothing visitors enter is saved, and the app hides its History page,
    which would otherwise show every visitor's entries to everyone. Read on each call, not once at import, so a
    setting that arrives after startup (Streamlit secrets) still takes effect."""
    return os.getenv("HDP_PUBLIC") == "1"


class Base(DeclarativeBase):
    pass


class Prediction(Base):
    __tablename__ = "predictions"
    __table_args__ = (
        CheckConstraint("age BETWEEN 1 AND 120"),
        CheckConstraint("sex IN (0, 1)"),
        CheckConstraint("cp BETWEEN 0 AND 3"),
        CheckConstraint("trestbps BETWEEN 50 AND 250"),
        CheckConstraint("chol BETWEEN 50 AND 700"),
        CheckConstraint("fbs IN (0, 1)"),
        CheckConstraint("restecg BETWEEN 0 AND 2"),
        CheckConstraint("thalach BETWEEN 50 AND 250"),
        CheckConstraint("exang IN (0, 1)"),
        CheckConstraint("oldpeak BETWEEN -3 AND 7"),
        CheckConstraint("slope BETWEEN 0 AND 2"),
        CheckConstraint("ca BETWEEN 0 AND 3"),
        CheckConstraint("thal BETWEEN 1 AND 3"),
        CheckConstraint("probability BETWEEN 0 AND 1"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    age: Mapped[int] = mapped_column(Integer)
    sex: Mapped[int] = mapped_column(Integer)
    cp: Mapped[int] = mapped_column(Integer)
    trestbps: Mapped[int] = mapped_column(Integer)
    chol: Mapped[int] = mapped_column(Integer)
    fbs: Mapped[int] = mapped_column(Integer)
    restecg: Mapped[int] = mapped_column(Integer)
    thalach: Mapped[int] = mapped_column(Integer)
    exang: Mapped[int] = mapped_column(Integer)
    oldpeak: Mapped[float] = mapped_column(Float)
    slope: Mapped[int] = mapped_column(Integer)
    ca: Mapped[int] = mapped_column(Integer)
    thal: Mapped[int] = mapped_column(Integer)
    probability: Mapped[float] = mapped_column(Float)
    risk_band: Mapped[str] = mapped_column(String(10))
    model_name: Mapped[str] = mapped_column(String(50))
    model_version: Mapped[str] = mapped_column(String(20))
    threshold: Mapped[float] = mapped_column(Float)


def log_prediction(patient: dict, probability: float, risk_band: str, bundle: dict, eng=None) -> int:
    """Insert one prediction row and return its id. Creates the table on first use."""
    eng = eng or engine
    Base.metadata.create_all(eng)
    row = Prediction(**patient, probability=probability, risk_band=risk_band, model_name=bundle["model_name"],
                     model_version=bundle["model_version"], threshold=bundle["threshold"])
    with Session(eng) as s:
        s.add(row)
        s.commit()
        return row.id
