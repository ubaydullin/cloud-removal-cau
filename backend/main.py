import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from config import settings
from routers.cloud_removal import router
from services.gee_service import init_gee

logging.basicConfig(
    level  = getattr(logging, settings.log_level.upper(), logging.INFO),
    format = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt= "%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Server starting...")
    try:
        init_gee()
    except Exception:
        logger.exception("GEE initialization failed; upload inference remains available")
    logger.info("Server ready")
    yield
    logger.info("Server shutting down")


app = FastAPI(
    title="Uzcosmos — Satellite Cloud Removal API",
    description=(
        "AI-powered cloud removal using Sentinel-1 (SAR) and Sentinel-2 (Optical) data fusion.\n\n"
        "**Core Endpoints:**\n"
        "- `POST /api/search` — Get list of cloudy images for a specific region.\n"
        "- `POST /api/analyze` — Process and remove clouds from the selected image using AI."
        "\n- `POST /api/analyze-upload` — Process a raw uploaded SAR/S2 model tensor without GEE."
    ),
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins  = ["*"],
    allow_methods  = ["*"],
    allow_headers  = ["*"]
)

app.include_router(router)


@app.get("/", tags=["Health"])
def root():
    return {
        "service": "Uzcosmos Cloud Removal API",
        "version": "1.0.0",
        "status":  "running",
        "docs":    "/docs"
    }

@app.get("/health", tags=["Health"])
def health():
    return {"status": "ok"}


# ── Serverni to'g'ridan-to'g'ri python main.py orqali yurgizish uchun ──
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)