"""Database connection. Tables are added in Phase 6."""
import os

from dotenv import load_dotenv
from sqlalchemy import create_engine

load_dotenv()

# Falls back to a local SQLite file so the project runs without Postgres.
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///hdp.db")

engine = create_engine(DATABASE_URL, pool_pre_ping=True)
