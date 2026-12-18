"""Root ASGI entrypoint so `uvicorn main:app --reload` works from the project root."""

from backend.main import app

__all__ = ["app"]
