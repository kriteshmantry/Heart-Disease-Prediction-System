"""Vercel entrypoint. The build step (copy_source.py) copies src/ and the model in next to this file."""
from src.api import app  # noqa: F401
