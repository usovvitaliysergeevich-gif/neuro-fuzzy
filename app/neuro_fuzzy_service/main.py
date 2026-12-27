"""ASGI entry point for the standalone neuro-fuzzy workflow API.

The older legacy router is retained for later reconciliation; the verified
workflow API is exposed here.
"""
from app.neuro_fuzzy_service.api.app import app

__all__ = ["app"]
