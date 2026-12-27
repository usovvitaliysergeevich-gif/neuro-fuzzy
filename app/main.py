"""Compatibility entrypoint for deployments expecting app.main:app."""
from app.neuro_fuzzy_service.main import app

@app.get("/", include_in_schema=False)
async def root():
    return {"message": "Welcome to Neuro-Fuzzy Service"}
