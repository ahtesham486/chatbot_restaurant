"""
Restaurant WhatsApp Chatbot — Entry Point
=========================================
Start with: python main.py
Or:         uvicorn main:app --host 0.0.0.0 --port 8000

On startup:
  1. Loads restaurant config
  2. Initialises SQLite orders database
  3. Auto-ingests menu into Qdrant if not already done
  4. Starts FastAPI server
"""
import asyncio
import logging
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# Configure logging before importing app modules
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
logging.getLogger("transformers").setLevel(logging.ERROR)

logger = logging.getLogger(__name__)

DEFAULT_RESTAURANT_ID = os.getenv("DEFAULT_RESTAURANT_ID", "restaurant_001")
PORT = int(os.getenv("PORT", 8000))


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown events."""
    # ── STARTUP ──
    logger.info("=" * 60)
    logger.info("  Restaurant WhatsApp Chatbot starting up...")
    logger.info("=" * 60)

    # 1. Load restaurant config
    try:
        from app.config_loader import get_restaurant_config, list_available_restaurants
        restaurants = list_available_restaurants()
        logger.info(f"Found {len(restaurants)} restaurant(s): {restaurants}")
        cfg = get_restaurant_config(DEFAULT_RESTAURANT_ID)
        logger.info(f"Default restaurant: {cfg.name} ({len(cfg.all_menu_items)} menu items)")
    except Exception as e:
        logger.error(f"Failed to load restaurant config: {e}")
        sys.exit(1)

    # 2. Initialise orders database
    try:
        from app.database import init_sqlite_db
        init_sqlite_db()
    except Exception as e:
        logger.error(f"Failed to init database: {e}")

    # 3. Auto-ingest menu into Qdrant if not already done
    try:
        from app.rag import collection_exists, ingest_menu, get_qdrant_client
        # Force-init the client so the lock is held by THIS process
        get_qdrant_client()
        if not collection_exists(DEFAULT_RESTAURANT_ID):
            logger.info(f"No menu index found. Ingesting menu for {DEFAULT_RESTAURANT_ID}...")
            logger.info("(First run: downloading embedding model ~25MB...)")
            count = ingest_menu(DEFAULT_RESTAURANT_ID, cfg.all_menu_items)
            logger.info(f"Menu ingestion complete: {count} items indexed")
        else:
            logger.info(f"Menu index already exists for {DEFAULT_RESTAURANT_ID} ✓")
    except Exception as e:
        logger.warning(f"Menu ingestion skipped: {e}")

    # 4. Check WAHA configuration
    waha_url = os.getenv("WAHA_URL", "http://localhost:3000")
    waha_session = os.getenv("WAHA_SESSION", "default")
    logger.info(f"WAHA URL: {waha_url} | Session: {waha_session}")
    logger.info("WAHA: Make sure Docker container is running → docker run -it -p 3000:3000 devlikeapro/waha")
    logger.info(f"WAHA Dashboard: {waha_url}/dashboard  (scan QR to connect your WhatsApp number)")

    # 5. Check LLM configuration
    groq_key = os.getenv("GROQ_API_KEY", "")
    if groq_key and groq_key != "YOUR_GROQ_API_KEY_HERE":
        logger.info("LLM: Groq configured ✓")
    else:
        logger.warning("LLM: GROQ_API_KEY not set — set it in .env (free at console.groq.com)")

    logger.info("=" * 60)
    logger.info(f"  Server ready on http://0.0.0.0:{PORT}")
    logger.info(f"  Webhook URL (set this in WAHA): http://YOUR_SERVER:{PORT}/webhook")
    logger.info(f"  Health check: http://localhost:{PORT}/health")
    logger.info(f"  WAHA Dashboard: {os.getenv('WAHA_URL', 'http://localhost:3000')}/dashboard")
    logger.info("=" * 60)

    yield

    # ── SHUTDOWN ──
    logger.info("Shutting down gracefully...")


# ─── Create FastAPI app ──────────────────────────────────────────────────────

app = FastAPI(
    title="Restaurant WhatsApp Chatbot",
    description="AI-powered WhatsApp ordering bot for restaurants",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# Register webhook routes
from app.webhook import router as webhook_router
app.include_router(webhook_router, prefix="")


@app.get("/")
async def root():
    return {
        "service": "Restaurant WhatsApp Chatbot",
        "version": "1.0.0",
        "status": "running",
        "docs": "/docs",
    }


# ─── Run ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=PORT,
        reload=False,
        workers=1,
        log_level=LOG_LEVEL.lower(),
    )
