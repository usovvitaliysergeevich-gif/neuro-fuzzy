"""FastAPI application with optional infrastructure lifecycle."""
from contextlib import asynccontextmanager
import logging
import os
import time
from uuid import uuid4
from fastapi import FastAPI, Depends, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from .router import router
from .data_tools import router as data_tools_router
from .auth import router as auth_router, require_roles, Principal
from .infrastructure import infra
from .observability import configure_logging

configure_logging()
logger = logging.getLogger("neuro_fuzzy.api")


@asynccontextmanager
async def lifespan(application: FastAPI):
    # Always close partially initialized clients if a dependency fails during startup.
    try:
        await infra.connect()
        yield
    finally:
        await infra.close()


app = FastAPI(
    title="Neuro-Fuzzy No-Code API",
    version="0.23.0",
    description="Neuro-Fuzzy API: dataset operations, nine processing operations, classical analysis methods and ANFIS training workflow; persistent infrastructure mode uses PostgreSQL, MinIO, Redis and NATS.",
    lifespan=lifespan,
)
# CORS is required by the future web frontend; origins are configurable via env.
cors_origins = [
    origin.strip()
    for origin in os.getenv("NEURO_FUZZY_CORS_ORIGINS", "*").split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins or ["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)
app.include_router(data_tools_router)
app.include_router(auth_router)


@app.middleware("http")
async def request_observability(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID") or str(uuid4())
    started = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        logger.exception("Unhandled request error", extra={"request_id": request_id})
        response = JSONResponse(
            status_code=500,
            content={"error": "internal_server_error", "request_id": request_id},
        )
    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    response.headers["X-Request-ID"] = request_id
    logger.info(
        "HTTP request completed",
        extra={"request_id": request_id},
    )
    logger.info("request_duration_ms=%s method=%s path=%s status=%s",
                elapsed_ms, request.method, request.url.path, response.status_code,
                extra={"request_id": request_id})
    return response


@app.get("/health", tags=["system"])
async def health():
    """Liveness probe: process is running."""
    return {"status": "ok", "service": "neuro-fuzzy-api", "version": "0.23.0"}


@app.get("/health/ready", tags=["system"])
async def readiness():
    """Readiness probe: all required infrastructure dependencies respond."""
    checks = await infra.check_ready()
    if not checks["ready"]:
        return JSONResponse(status_code=503, content={
            "status": "not_ready", "service": "neuro-fuzzy-api",
            "dependencies": checks,
        })
    return {"status": "ready", "service": "neuro-fuzzy-api",
            "dependencies": checks}



@app.get("/api/v1/admin/diagnostics", tags=["administration"])
async def admin_diagnostics(principal: Principal = Depends(require_roles("admin"))):
    """Administrative endpoint demonstrating role-based access control."""
    return {
        "requested_by": principal.username,
        "roles": list(principal.roles),
        "infrastructure": infra.health(),
    }
