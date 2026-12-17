"""Vercel entrypoint: Vercel's Flask support loads the `app` object from app.py."""
from api.index import app  # noqa: F401
