"""
database.py — Async MongoDB connection manager using Motor.
Connects at FastAPI startup and supports automatic lazy reconnection
if an initial startup connection encounters a transient network/DNS delay.
"""

import asyncio
import logging
from typing import Optional
from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase
from pymongo import IndexModel, ASCENDING, DESCENDING

logger = logging.getLogger(__name__)

# Global references set during lifespan startup
client: Optional[AsyncIOMotorClient] = None
db: Optional[AsyncIOMotorDatabase] = None

# Saved config for lazy reconnect
_mongo_url: str = ""
_db_name: str = "parkinson_xai"
_connect_lock: Optional[asyncio.Lock] = None


def configure_db(mongo_url: str, db_name: str = "parkinson_xai") -> None:
    """Store MongoDB configuration so lazy reconnection can recover after transient errors."""
    global _mongo_url, _db_name
    _mongo_url = (mongo_url or "").strip()
    _db_name = db_name or "parkinson_xai"


async def connect_db(mongo_url: str, db_name: str = "parkinson_xai") -> None:
    """Initialize Motor client and create all indexes."""
    global client, db

    configure_db(mongo_url, db_name)
    logger.info("Connecting to MongoDB...")
    new_client = AsyncIOMotorClient(
        _mongo_url,
        serverSelectionTimeoutMS=15000,
        connectTimeoutMS=15000,
        socketTimeoutMS=20000,
    )

    try:
        # Ping to verify connection before exposing client/db globally
        await new_client.admin.command("ping")
        if client is not None:
            client.close()
        client = new_client
        db = client[_db_name]
        logger.info(f"Connected to MongoDB — database: '{_db_name}'")
        await _create_indexes()
    except Exception:
        new_client.close()
        raise


async def ensure_connected() -> bool:
    """Return True if connected, or attempt to reconnect once if configured."""
    global _connect_lock
    if db is not None:
        return True
    if not _mongo_url or _mongo_url == "PASTE_YOUR_MONGODB_ATLAS_URL_HERE":
        return False

    if _connect_lock is None:
        _connect_lock = asyncio.Lock()

    async with _connect_lock:
        if db is not None:
            return True
        try:
            await connect_db(_mongo_url, _db_name)
            return db is not None
        except Exception as e:
            logger.warning(f"MongoDB lazy reconnect failed: {type(e).__name__}: {e}")
            return False


async def close_db() -> None:
    """Close Motor client on shutdown."""
    global client, db
    if client:
        client.close()
        client = None
        db = None
        logger.info("MongoDB connection closed.")


async def _create_indexes() -> None:
    """Create all collection indexes idempotently."""
    global db

    # ── predictions collection ──────────────────────────────────────────
    pred_col = db["predictions"]
    await pred_col.create_indexes([
        IndexModel([("timestamp", DESCENDING)], name="idx_timestamp_desc"),
        IndexModel([("session_id", ASCENDING)], name="idx_session_id"),
        IndexModel([("detection.label", ASCENDING)], name="idx_detection_label"),
    ])

    # ── model_stats collection ──────────────────────────────────────────
    stats_col = db["model_stats"]
    await stats_col.create_indexes([
        IndexModel([("updated_at", DESCENDING)], name="idx_updated_at_desc"),
    ])

    # ── sessions collection ─────────────────────────────────────────────
    sess_col = db["sessions"]
    await sess_col.create_indexes([
        IndexModel([("session_id", ASCENDING)], unique=True, name="idx_session_unique"),
        IndexModel([("last_active", DESCENDING)], name="idx_last_active"),
    ])

    # ── users collection ────────────────────────────────────────────────
    users_col = db["users"]
    await users_col.create_indexes([
        IndexModel([("email", ASCENDING)], unique=True, name="idx_user_email_unique"),
        IndexModel([("role", ASCENDING)], name="idx_user_role"),
        IndexModel([("created_at", DESCENDING)], name="idx_user_created_at"),
    ])

    # ── logins collection ───────────────────────────────────────────────
    logins_col = db["logins"]
    await logins_col.create_indexes([
        IndexModel([("timestamp", DESCENDING)], name="idx_login_timestamp_desc"),
        IndexModel([("email", ASCENDING)], name="idx_login_email"),
        IndexModel([("status", ASCENDING)], name="idx_login_status"),
    ])

    logger.info("MongoDB indexes ensured for all collections.")


def get_db() -> AsyncIOMotorDatabase:
    """FastAPI dependency: returns the active database handle (may be None)."""
    return db


def is_connected() -> bool:
    """Returns True if MongoDB is connected."""
    return db is not None


def get_predictions_col():
    if db is None:
        return None
    return db["predictions"]


def get_stats_col():
    if db is None:
        return None
    return db["model_stats"]


def get_sessions_col():
    if db is None:
        return None
    return db["sessions"]


def get_users_col():
    if db is None:
        return None
    return db["users"]


def get_logins_col():
    if db is None:
        return None
    return db["logins"]
