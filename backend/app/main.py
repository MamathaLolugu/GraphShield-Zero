"""
GraphShield-Zero — FastAPI Backend Main Application
====================================================
Entry point for the backend server.

Start with:
    conda activate graphshield
    cd backend
    uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

Then open: http://localhost:8000/docs  (Swagger UI)
"""

from fastapi import FastAPI, Depends
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import logging

from app.config import CFG

log = logging.getLogger("graphshield")
logging.basicConfig(
    level  = getattr(logging, CFG.log_level),
    format = "[%(asctime)s] [%(levelname)s] %(name)s — %(message)s",
    datefmt= "%H:%M:%S",
)


# ── Lifespan (startup / shutdown) ─────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("=" * 60)
    log.info("  GraphShield-Zero Backend Starting Up")
    log.info(f"  API: http://{CFG.api_host}:{CFG.api_port}")
    log.info(f"  Docs: http://localhost:{CFG.api_port}/docs")
    log.info("=" * 60)
    yield
    log.info("GraphShield-Zero Backend Shutting Down")


# ── App instance ──────────────────────────────────────────────────────────────
app = FastAPI(
    title       = "GraphShield-Zero API",
    description = (
        "Self-Supervised Spatio-Temporal Graph Transformer for "
        "Zero-Day Network Intrusion Detection.\n\n"
        "This API connects the trained ML models to the React frontend."
    ),
    version     = "1.0.0",
    docs_url    = "/docs",
    redoc_url   = "/redoc",
    lifespan    = lifespan,
)

# ── CORS (allow React frontend) ───────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins     = CFG.cors_origins + ["*"],
    allow_credentials = True,
    allow_methods     = ["*"],
    allow_headers     = ["*"],
)

# ── Include routers ───────────────────────────────────────────────────────────
from app.api import auth, health, dataset, model, predict, alerts, explain, graph, monitoring

_auth_deps = [Depends(auth.require_auth)]

app.include_router(auth.router,       prefix="/api/v1", tags=["Authentication"])
app.include_router(health.router,     prefix="/api/v1", tags=["Health"])
app.include_router(dataset.router,    prefix="/api/v1", tags=["Dataset"],                   dependencies=_auth_deps)
app.include_router(model.router,      prefix="/api/v1", tags=["Model"],                     dependencies=_auth_deps)
app.include_router(predict.router,    prefix="/api/v1", tags=["Prediction"],                dependencies=_auth_deps)
app.include_router(alerts.router,     prefix="/api/v1", tags=["Alerts"],                    dependencies=_auth_deps)
app.include_router(explain.router,    prefix="/api/v1", tags=["Explainability"],            dependencies=_auth_deps)
app.include_router(graph.router,      prefix="/api/v1", tags=["Graph Topology"],            dependencies=_auth_deps)
app.include_router(monitoring.router, prefix="/api/v1", tags=["Website & App Monitoring"],  dependencies=_auth_deps)


@app.get("/", tags=["Root"])
async def root():
    return {
        "message": "GraphShield-Zero API is running",
        "docs":    "/docs",
        "version": "1.0.0",
    }
