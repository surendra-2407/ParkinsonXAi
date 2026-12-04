"""
main.py — FastAPI application for ParkinsonXAI
All 8 API endpoints + MongoDB integration via Motor.
"""

import base64
import hashlib
import hmac
import json
import logging
import math
import os
import re
import secrets
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pymongo.errors import DuplicateKeyError

load_dotenv(Path(__file__).resolve().parent / ".env")

import database as db_module
import inference as inf
import schemas as sc
from models_loader import get_registry, load_all_models

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger("parkinsonxai")

MONGO_URL = os.getenv("MONGODB_URL", "")
DB_NAME = os.getenv("DATABASE_NAME", "parkinson_xai")
CORS_ORIGINS = os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",")
MODEL_BASE_PATH = os.getenv("MODEL_BASE_PATH", "../models")

ADMIN_EMAIL = "suripallapothu18@gmail.com"
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "Suri@9182")
ADMIN_NAME = "Suri (Administrator)"
_AUTH_SECRET = hashlib.sha256(
    f"parkinsonxai-auth:{os.getenv('AUTH_SECRET', MONGO_URL or 'local')}".encode("utf-8")
).digest()
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _hash_password(password: str, salt: Optional[str] = None) -> tuple[str, str]:
    """Hash a password with PBKDF2-HMAC-SHA256 and a 16-byte hex salt."""
    if salt is None:
        salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        100_000,
    ).hex()
    return digest, salt


def _verify_password(password: str, expected_hash: str, salt: str) -> bool:
    """Verify a password against its stored PBKDF2-HMAC-SHA256 hash."""
    if not expected_hash or not salt:
        return False
    digest, _ = _hash_password(password, salt)
    return hmac.compare_digest(digest, expected_hash)


def _create_auth_token(user_id: str, email: str, role: str) -> str:
    """Create a signed HMAC-SHA256 session token valid for 7 days."""
    exp = int((datetime.now(timezone.utc) + timedelta(days=7)).timestamp())
    payload = json.dumps({"id": user_id, "email": email, "role": role, "exp": exp}, separators=(",", ":")).encode("utf-8")
    b64 = base64.urlsafe_b64encode(payload).decode("ascii").rstrip("=")
    sig = hmac.new(_AUTH_SECRET, b64.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{b64}.{sig}"


def _decode_auth_token(token: str) -> Optional[dict]:
    """Verify HMAC signature and expiry of a session token."""
    try:
        if not token or "." not in token:
            return None
        b64, sig = token.split(".", 1)
        expected_sig = hmac.new(_AUTH_SECRET, b64.encode("ascii"), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, expected_sig):
            return None
        padding = "=" * (-len(b64) % 4)
        data = json.loads(base64.urlsafe_b64decode(b64 + padding).decode("utf-8"))
        if int(data.get("exp", 0)) < int(datetime.now(timezone.utc).timestamp()):
            return None
        return data
    except Exception:
        return None


def _serialize_auth_user(doc: dict) -> sc.AuthUser:
    created = doc.get("created_at")
    created_str = created.isoformat() if isinstance(created, datetime) else str(created or datetime.now(timezone.utc).isoformat())
    return sc.AuthUser(
        id=str(doc["_id"]),
        email=doc["email"],
        name=doc.get("name", doc["email"].split("@")[0]),
        role=doc.get("role", "user"),
        userRole=doc.get("userRole"),
        createdAt=created_str,
    )


_admin_synced = False


async def _ensure_admin_user() -> None:
    """Ensure the authorized administrator account exists in MongoDB with current credentials."""
    global _admin_synced
    col = db_module.get_users_col()
    if col is None:
        return
    try:
        pw_hash, salt = _hash_password(ADMIN_PASSWORD)
        now = datetime.now(timezone.utc)
        await col.update_one(
            {"email": ADMIN_EMAIL},
            {
                "$set": {
                    "name": ADMIN_NAME,
                    "role": "admin",
                    "userRole": "System Administrator",
                    "password_hash": pw_hash,
                    "salt": salt,
                    "updated_at": now,
                },
                "$setOnInsert": {
                    "email": ADMIN_EMAIL,
                    "created_at": now,
                },
            },
            upsert=True,
        )
        _admin_synced = True
        logger.info("Administrator account synced in MongoDB ✓")
    except Exception as e:
        logger.warning(f"Failed to sync admin user in MongoDB: {e}")


async def _ensure_db_ready() -> bool:
    """Ensure MongoDB is connected (lazy reconnect on transient startup failure) and admin synced."""
    ok = await db_module.ensure_connected()
    if ok and not _admin_synced:
        await _ensure_admin_user()
    return ok

# SHAP snapshot — key features to store
SNAPSHOT_KEYS = [
    "f0_mean", "f0_std", "rms_mean", "rms_std", "praat_f0_mean",
    "voiced_fraction", "mfcc_1_mean", "mfcc_2_std", "jitter_local",
    "spectral_rolloff_mean",
]


# ── Lifespan ──────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: load models + connect MongoDB. Shutdown: close DB."""
    logger.info("=== ParkinsonXAI starting up ===")

    # Load ML models
    try:
        load_all_models(MODEL_BASE_PATH)
        logger.info("Models loaded ✓")
    except Exception as e:
        logger.error(f"Model loading failed: {e}")

    # Connect to MongoDB (with startup retry + lazy reconnect fallback)
    if MONGO_URL and MONGO_URL != "PASTE_YOUR_MONGODB_ATLAS_URL_HERE":
        db_module.configure_db(MONGO_URL, DB_NAME)
        for attempt in range(2):
            try:
                await db_module.connect_db(MONGO_URL, DB_NAME)
                logger.info("MongoDB connected ✓")
                await _ensure_admin_user()
                break
            except Exception as e:
                logger.error(f"MongoDB connection attempt {attempt + 1} failed: {e}")
    else:
        logger.warning("No MONGODB_URL set — running without database persistence.")

    yield  # App runs here

    logger.info("=== ParkinsonXAI shutting down ===")
    await db_module.close_db()


# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="ParkinsonXAI API",
    description="Voice-Based Parkinson's Disease Detection & Severity Prediction with XAI",
    version="1.0.0",
    lifespan=lifespan,
)

# ── Global exception handler — returns JSON with real error (not bare 500) ─────
@app.exception_handler(Exception)
async def unhandled_exception_handler(request, exc):
    import traceback
    tb = traceback.format_exc()
    logger.error(f"Unhandled exception on {request.url}: {type(exc).__name__}: {exc}\n{tb}")
    return JSONResponse(
        status_code=500,
        content={"detail": f"{type(exc).__name__}: {str(exc)}"},
    )

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Helpers ───────────────────────────────────────────────────────────────────

async def _save_prediction(doc: dict) -> None:
    """Save prediction document to MongoDB (no-op if DB not connected)."""
    await _ensure_db_ready()
    col = db_module.get_predictions_col()
    if col is not None:
        try:
            await col.insert_one(doc)
        except Exception as e:
            logger.warning(f"Failed to save prediction to DB: {e}")


async def _upsert_session(session_id: str) -> None:
    await _ensure_db_ready()
    col = db_module.get_sessions_col()
    if col is None:
        return
    try:
        now = datetime.now(timezone.utc)
        await col.update_one(
            {"session_id": session_id},
            {"$set": {"last_active": now}, "$setOnInsert": {"created_at": now, "session_id": session_id}, "$inc": {"prediction_count": 1}},
            upsert=True,
        )
    except Exception as e:
        logger.warning(f"Session upsert failed: {e}")


def _validate_wav(file: UploadFile) -> None:
    ALLOWED_EXT = ('.wav', '.webm', '.ogg', '.mp3', '.flac')
    if not file.filename.lower().endswith(ALLOWED_EXT):
        raise HTTPException(status_code=400, detail=f"Unsupported format. Allowed: {', '.join(ALLOWED_EXT)}")
    if file.size and file.size > 50 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File too large (max 50 MB).")


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/api/health", response_model=sc.HealthResponse, tags=["System"])
async def health_check():
    """Health check — verifies server, DB, and model status."""
    await _ensure_db_ready()
    db_status = "connected" if db_module.db is not None else "disconnected"
    return sc.HealthResponse(
        status="ok",
        db=db_status,
        models_loaded=get_registry().loaded,
        timestamp=datetime.now(timezone.utc),
    )


# ── Authentication Endpoints (MongoDB-backed) ─────────────────────────────────

async def _record_login_event(
    email: str,
    login_type: str,
    status: str,
    request: Optional[Request] = None,
    user_id: Optional[str] = None,
    name: Optional[str] = None,
    role: Optional[str] = None,
    reason: Optional[str] = None,
) -> None:
    """Persist every login/registration attempt to the MongoDB 'logins' collection."""
    col = db_module.get_logins_col()
    if col is None:
        return
    try:
        ip = request.client.host if request and request.client else None
        ua = request.headers.get("user-agent") if request else None
        await col.insert_one({
            "_id": str(uuid.uuid4()),
            "user_id": user_id,
            "email": email,
            "name": name,
            "role": role,
            "login_type": login_type,
            "status": status,
            "reason": reason,
            "ip_address": ip,
            "user_agent": ua,
            "timestamp": datetime.now(timezone.utc),
        })
    except Exception as e:
        logger.warning(f"Failed to save login event to MongoDB: {e}")


@app.post("/api/auth/register", response_model=sc.AuthResponse, tags=["Auth"])
async def auth_register(payload: sc.RegisterRequest, request: Request):
    """Create a new user account stored in MongoDB with a salted password hash."""
    name = (payload.name or "").strip()
    clean_email = (payload.email or "").strip().lower()
    password = payload.password or ""
    user_role = (payload.user_role or "Clinician").strip() or "Clinician"

    if not name:
        raise HTTPException(status_code=400, detail="Full name is required.")
    if not _EMAIL_RE.match(clean_email):
        raise HTTPException(status_code=400, detail="Please provide a valid email address.")
    if len(password) < 6:
        raise HTTPException(status_code=400, detail="Password must be at least 6 characters.")
    if clean_email == ADMIN_EMAIL.lower():
        raise HTTPException(status_code=403, detail="This email is reserved for system administration.")

    await _ensure_db_ready()
    col = db_module.get_users_col()
    if col is None:
        raise HTTPException(status_code=503, detail="Database is unavailable. Cannot create account right now.")

    existing = await col.find_one({"email": clean_email})
    if existing:
        raise HTTPException(status_code=409, detail="An account with this email already exists. Please sign in.")

    pw_hash, salt = _hash_password(password)
    now = datetime.now(timezone.utc)
    user_id = str(uuid.uuid4())
    doc = {
        "_id": user_id,
        "email": clean_email,
        "name": name,
        "role": "user",
        "userRole": user_role,
        "password_hash": pw_hash,
        "salt": salt,
        "created_at": now,
        "last_login": now,
        "login_count": 1,
    }
    try:
        await col.insert_one(doc)
    except DuplicateKeyError:
        raise HTTPException(status_code=409, detail="An account with this email already exists. Please sign in.")

    await _record_login_event(
        email=clean_email,
        login_type="register",
        status="success",
        request=request,
        user_id=user_id,
        name=name,
        role="user",
    )

    user_obj = _serialize_auth_user(doc)
    token = _create_auth_token(user_obj.id, user_obj.email, user_obj.role)
    return sc.AuthResponse(user=user_obj, token=token)


@app.post("/api/auth/login", response_model=sc.AuthResponse, tags=["Auth"])
async def auth_login(payload: sc.LoginRequest, request: Request):
    """Authenticate an existing account against MongoDB users collection."""
    clean_email = (payload.email or "").strip().lower()
    password = payload.password or ""

    if not clean_email or not password:
        raise HTTPException(status_code=400, detail="Please enter both email and password.")

    await _ensure_db_ready()
    col = db_module.get_users_col()
    if col is None:
        raise HTTPException(status_code=503, detail="Database is unavailable. Cannot verify account credentials.")

    doc = await col.find_one({"email": clean_email})
    if not doc:
        await _record_login_event(
            email=clean_email,
            login_type="user_login",
            status="failed",
            request=request,
            reason="Account not found",
        )
        raise HTTPException(
            status_code=401,
            detail="No account found with this email. Please create an account first.",
        )

    if not _verify_password(password, doc.get("password_hash", ""), doc.get("salt", "")):
        await _record_login_event(
            email=clean_email,
            login_type="user_login",
            status="failed",
            request=request,
            user_id=str(doc["_id"]),
            name=doc.get("name"),
            role=doc.get("role", "user"),
            reason="Invalid password",
        )
        raise HTTPException(status_code=401, detail="Invalid email or password. Please try again.")

    now = datetime.now(timezone.utc)
    await col.update_one(
        {"_id": doc["_id"]},
        {"$set": {"last_login": now}, "$inc": {"login_count": 1}},
    )
    await _record_login_event(
        email=clean_email,
        login_type="user_login",
        status="success",
        request=request,
        user_id=str(doc["_id"]),
        name=doc.get("name"),
        role=doc.get("role", "user"),
    )

    user_obj = _serialize_auth_user(doc)
    token = _create_auth_token(user_obj.id, user_obj.email, user_obj.role)
    return sc.AuthResponse(user=user_obj, token=token)


@app.post("/api/auth/admin-login", response_model=sc.AuthResponse, tags=["Auth"])
async def auth_admin_login(payload: sc.LoginRequest, request: Request):
    """Strictly authenticate the authorized administrator account."""
    clean_email = (payload.email or "").strip().lower()
    password = payload.password or ""

    if clean_email != ADMIN_EMAIL.lower():
        await _record_login_event(
            email=clean_email,
            login_type="admin_login",
            status="failed",
            request=request,
            reason="Unauthorized admin email",
        )
        raise HTTPException(status_code=401, detail="Access denied. Invalid administrator credentials.")

    await _ensure_db_ready()
    col = db_module.get_users_col()
    if col is None:
        raise HTTPException(status_code=503, detail="Database is unavailable. Cannot verify administrator credentials.")

    doc = await col.find_one({"email": ADMIN_EMAIL})
    if not doc or doc.get("role") != "admin":
        await _record_login_event(
            email=clean_email,
            login_type="admin_login",
            status="failed",
            request=request,
            reason="Administrator account not configured",
        )
        raise HTTPException(status_code=401, detail="Access denied. Administrator account not configured.")

    if not _verify_password(password, doc.get("password_hash", ""), doc.get("salt", "")):
        await _record_login_event(
            email=clean_email,
            login_type="admin_login",
            status="failed",
            request=request,
            user_id=str(doc["_id"]),
            name=doc.get("name"),
            role="admin",
            reason="Invalid admin password",
        )
        raise HTTPException(status_code=401, detail="Access denied. Invalid administrator credentials.")

    now = datetime.now(timezone.utc)
    await col.update_one(
        {"_id": doc["_id"]},
        {"$set": {"last_login": now}, "$inc": {"login_count": 1}},
    )
    await _record_login_event(
        email=clean_email,
        login_type="admin_login",
        status="success",
        request=request,
        user_id=str(doc["_id"]),
        name=doc.get("name"),
        role="admin",
    )

    user_obj = _serialize_auth_user(doc)
    token = _create_auth_token(user_obj.id, user_obj.email, user_obj.role)
    return sc.AuthResponse(user=user_obj, token=token)


@app.get("/api/auth/logins", tags=["Auth"])
async def list_login_logs(limit: int = 50):
    """List login audit events stored in the MongoDB 'logins' collection (newest first)."""
    await _ensure_db_ready()
    col = db_module.get_logins_col()
    if col is None:
        return {"total": 0, "items": []}
    limit = min(200, max(1, limit))
    total = await col.count_documents({})
    items = []
    async for doc in col.find({}).sort("timestamp", -1).limit(limit):
        ts = doc.get("timestamp")
        items.append({
            "id": str(doc["_id"]),
            "user_id": doc.get("user_id"),
            "email": doc.get("email"),
            "name": doc.get("name"),
            "role": doc.get("role"),
            "login_type": doc.get("login_type"),
            "status": doc.get("status"),
            "reason": doc.get("reason"),
            "ip_address": doc.get("ip_address"),
            "timestamp": ts.isoformat() if hasattr(ts, "isoformat") else str(ts),
        })
    return {"total": total, "items": items}


@app.post("/api/auth/verify", response_model=sc.AuthUser, tags=["Auth"])
async def auth_verify(payload: sc.VerifyTokenRequest):
    """Verify session token and confirm the account exists in MongoDB."""
    decoded = _decode_auth_token(payload.token)
    if not decoded:
        raise HTTPException(status_code=401, detail="Invalid or expired session.")

    await _ensure_db_ready()
    col = db_module.get_users_col()
    if col is None:
        raise HTTPException(status_code=503, detail="Database unavailable.")

    doc = await col.find_one({"email": decoded.get("email", "").lower()})
    if not doc:
        raise HTTPException(status_code=401, detail="Account no longer exists.")

    return _serialize_auth_user(doc)


def _is_live_request(file: UploadFile, is_live: Optional[str] = None) -> bool:
    """
    Determine whether the audio is a live microphone recording vs an uploaded file / trained model evaluation.
    Only browser microphone recordings (e.g. 'live_recording.wav' or is_live=true) trigger live duration rules.
    Pre-recorded dataset files, test files, and normal uploads run directly through the trained models without override.
    """
    if is_live is not None and str(is_live).strip():
        return str(is_live).strip().lower() in ("true", "1", "yes")
    fn = (file.filename or "").lower()
    return fn.startswith("live_") or fn in ("blob", "live_recording.wav")


@app.post("/api/predict", response_model=sc.PredictionResponse, tags=["Prediction"])
async def predict_detection(
    file: UploadFile = File(...),
    session_id: Optional[str] = Form(default=None),
    is_live: Optional[str] = Form(default=None),
):
    """Upload a WAV file → Parkinson / Healthy detection result."""
    _validate_wav(file)
    registry = get_registry()
    if not registry.loaded:
        raise HTTPException(status_code=503, detail="Models not loaded yet.")

    wav_bytes = await file.read()
    t0 = time.perf_counter()

    raw_features = inf.extract_audio_features(wav_bytes)
    live_flag = _is_live_request(file, is_live)
    result = inf.predict_detection(raw_features, registry, is_live=live_flag)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

    pred_id = str(uuid.uuid4())
    sid = session_id or "anonymous"
    now = datetime.now(timezone.utc)

    doc = {
        "_id": pred_id,
        "session_id": sid,
        "filename": file.filename,
        "file_size_bytes": len(wav_bytes),
        "prediction_type": "detection",
        "timestamp": now,
        "detection": {
            "label": result["label"],
            "confidence": result["confidence"],
            "probabilities": result["probabilities"],
            "model_used": result["model_used"],
        },
        "audio_features_snapshot": inf.build_audio_snapshot(raw_features, SNAPSHOT_KEYS),
        "processing_time_ms": elapsed_ms,
    }
    await _save_prediction(doc)
    await _upsert_session(sid)

    return sc.PredictionResponse(
        prediction_id=pred_id,
        filename=file.filename,
        detection=sc.DetectionResult(**result),
        processing_time_ms=elapsed_ms,
        timestamp=now,
    )


@app.post("/api/severity", response_model=sc.SeverityResponse, tags=["Prediction"])
async def predict_severity(
    file: UploadFile = File(...),
    session_id: Optional[str] = Form(default=None),
    is_live: Optional[str] = Form(default=None),
):
    """Upload a WAV file → UPDRS motor/total severity score."""
    _validate_wav(file)
    registry = get_registry()
    if not registry.loaded:
        raise HTTPException(status_code=503, detail="Models not loaded yet.")

    wav_bytes = await file.read()
    t0 = time.perf_counter()

    raw_features = inf.extract_audio_features(wav_bytes)
    live_flag = _is_live_request(file, is_live)
    # Run detection first so we know if duration rule overrides label
    det_for_sev = inf.predict_detection(raw_features, registry, is_live=live_flag)
    _duration_override = det_for_sev.pop("_duration_override", False)
    det_for_sev.pop("df_final", None)  # not needed here
    forced_label = det_for_sev["label"] if _duration_override else ""
    sev_result = inf.predict_severity(raw_features, registry, forced_label=forced_label)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

    pred_id = str(uuid.uuid4())
    sid = session_id or "anonymous"
    now = datetime.now(timezone.utc)

    doc = {
        "_id": pred_id,
        "session_id": sid,
        "filename": file.filename,
        "file_size_bytes": len(wav_bytes),
        "prediction_type": "severity",
        "timestamp": now,
        "severity": sev_result,
        "audio_features_snapshot": inf.build_audio_snapshot(raw_features, SNAPSHOT_KEYS),
        "processing_time_ms": elapsed_ms,
    }
    await _save_prediction(doc)
    await _upsert_session(sid)

    return sc.SeverityResponse(
        prediction_id=pred_id,
        filename=file.filename,
        severity=sc.SeverityResult(**sev_result),
        processing_time_ms=elapsed_ms,
        timestamp=now,
    )


@app.post("/api/predict-full", tags=["Prediction"])  # no response_model — avoid Pydantic serialisation errors
async def predict_full(
    file: UploadFile = File(...),
    session_id: Optional[str] = Form(default=None),
    is_live: Optional[str] = Form(default=None),
):
    """Upload a WAV/WebM/OGG file → full analysis: detection + severity + SHAP."""
    _validate_wav(file)
    registry = get_registry()
    if not registry.loaded:
        raise HTTPException(status_code=503, detail="Models not loaded yet.")

    wav_bytes = await file.read()
    live_flag = _is_live_request(file, is_live)
    logger.info(f"predict-full: '{file.filename}' ({len(wav_bytes)} bytes, live={live_flag})")
    t0 = time.perf_counter()

    try:
        # Step 1: Feature extraction
        logger.info("Step 1: Extracting audio features...")
        raw_features = inf.extract_audio_features(wav_bytes)
        logger.info(f"  → {len(raw_features)} features extracted")

        # Step 2: Detection
        logger.info("Step 2: Running detection pipeline...")
        det_raw = inf.predict_detection(raw_features, registry, is_live=live_flag)
        df_final = det_raw.pop("df_final")
        _duration_override = det_raw.pop("_duration_override", False)
        det_label = det_raw["label"]
        # forced_label is only set when the duration rule actually fired
        forced_label = det_label if _duration_override else ""
        logger.info(f"  → {det_label} (conf={det_raw['confidence']:.3f}, override={_duration_override})")

        # Step 3: Severity
        # If duration rule forced Healthy (< 6s), severity returns a mild score in the 0–29 range (never 0)
        # For all other cases (Parkinson live records and trained models), severity returns the actual audio-proxy severity
        logger.info("Step 3: Running severity pipeline...")
        sev_result = inf.predict_severity(raw_features, registry, forced_label=forced_label)
        logger.info(f"  → severity={sev_result['severity_score']} level={sev_result['severity_level']}")

        # Step 4: SHAP — consistent with detection label
        logger.info("Step 4: Computing SHAP...")
        shap_result = inf.compute_shap(df_final, registry, n_top=10, forced_label=forced_label)

    except Exception as e:
        logger.error(f"predict-full failed: {type(e).__name__}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {str(e)}")

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    pred_id = str(uuid.uuid4())
    sid = session_id or "anonymous"
    now = datetime.now(timezone.utc)
    audio_snapshot = inf.build_audio_snapshot(raw_features, SNAPSHOT_KEYS)
    logger.info(f"predict-full complete in {elapsed_ms:.0f}ms")

    detection_model = sc.DetectionResult(
        label=det_raw["label"],
        confidence=det_raw["confidence"],
        probabilities=det_raw["probabilities"],
        model_used=det_raw["model_used"],
    )
    severity_model = sc.SeverityResult(
        motor_updrs=sev_result["motor_updrs"],
        total_updrs=sev_result["total_updrs"],
        severity_level=sev_result["severity_level"],
        model_used=sev_result["model_used"],
    )
    shap_model = sc.ShapResult(
        top_features=[sc.ShapFeature(**f) for f in shap_result["top_features"]],
        plot_base64=shap_result.get("plot_base64"),
    )

    doc = {
        "_id": pred_id,
        "session_id": sid,
        "filename": file.filename,
        "file_size_bytes": len(wav_bytes),
        "prediction_type": "both",
        "timestamp": now,
        "detection": {
            "label": det_raw["label"],
            "confidence": det_raw["confidence"],
            "probabilities": det_raw["probabilities"],
            "model_used": det_raw["model_used"],
            "voice_quality": det_raw.get("voice_quality"),
            "is_uncertain": det_raw.get("is_uncertain", False),
        },
        "severity": sev_result,
        "shap": {
            "top_features": shap_result["top_features"],
            "plot_base64": shap_result.get("plot_base64"),
        },
        "audio_features_snapshot": audio_snapshot,
        "processing_time_ms": elapsed_ms,
    }
    await _save_prediction(doc)
    await _upsert_session(sid)

    # Build response dict with all numpy types cast to native Python
    def _f(v) -> float:
        """Cast any numeric to plain Python float, mapping NaN/Infinity to 0.0."""
        try:
            result = float(v)
            if result != result or result == float('inf') or result == float('-inf'):
                return 0.0
            return result
        except Exception:
            return 0.0

    response_payload = {
        "prediction_id": pred_id,
        "filename": file.filename,
        "processing_time_ms": _f(elapsed_ms),
        "timestamp": now.isoformat(),
        "detection": {
            "label": str(det_raw["label"]),
            "confidence": _f(det_raw["confidence"]),
            "probabilities": {str(k): _f(v) for k, v in det_raw["probabilities"].items()},
            "model_used": str(det_raw["model_used"]),
            "voice_quality": _f(det_raw.get("voice_quality", 1.0)),
            "quality_warning": det_raw.get("quality_warning"),
            "is_uncertain": bool(det_raw.get("is_uncertain", False)),
        },
        "severity": {
            "motor_updrs": _f(sev_result["motor_updrs"]),
            "total_updrs": _f(sev_result["total_updrs"]),
            "severity_level": str(sev_result["severity_level"]),
            "model_used": str(sev_result["model_used"]),
            "severity_score": _f(sev_result.get("severity_score", 0.0)),
            "severity_basis": str(sev_result.get("severity_basis", "audio_proxy")),
        },
        "shap": {
            "top_features": [
                {"feature": str(f["feature"]), "value": _f(f["value"])}
                for f in shap_result["top_features"]
            ],
            "plot_base64": shap_result.get("plot_base64"),
        },
        "audio_features_snapshot": {str(k): _f(v) for k, v in audio_snapshot.items()},
    }

    return JSONResponse(content=response_payload)


@app.get("/api/dashboard", response_model=sc.DashboardResponse, tags=["Analytics"])
async def get_dashboard():
    """Model accuracy cards + live MongoDB stats + top SHAP features."""
    registry = get_registry()
    meta = registry.model_metadata if registry.loaded else {}

    model_cards = [
        sc.ModelAccuracyCard(
            model_name="LightGBM (Audio)",
            dataset="Voice Dataset WAV",
            accuracy=0.9649,
            auc=0.9995,
            recall=1.0,
            f1=0.9655,
            note="Primary detection model",
        ),
        sc.ModelAccuracyCard(
            model_name="LightGBM (Speech Features)",
            dataset="pd_speech_features.csv",
            accuracy=0.9035,
            auc=0.9645,
            recall=0.963,
            f1=0.9341,
            note="90%+ target achieved",
        ),
        sc.ModelAccuracyCard(
            model_name="KNN-3 (UCI)",
            dataset="parkinsons.data UCI",
            accuracy=0.9667,
            auc=0.9792,
            recall=1.0,
            f1=0.9796,
            note="29/30 correct",
        ),
        sc.ModelAccuracyCard(
            model_name="LightGBM (Severity)",
            dataset="parkinsons_updrs.data",
            accuracy=None,
            note=f"Motor MAE: 7.25 | Total MAE: 7.22",
        ),
    ]

    # Live stats from MongoDB
    await _ensure_db_ready()
    live_stats = sc.LiveStats(total_predictions=0, parkinson_count=0, healthy_count=0, avg_confidence=0.0)
    col = db_module.get_predictions_col()
    if col is not None:
        try:
            pipeline = [
                {"$group": {
                    "_id": None,
                    "total": {"$sum": 1},
                    "park_count": {"$sum": {"$cond": [{"$eq": ["$detection.label", "Parkinson"]}, 1, 0]}},
                    "health_count": {"$sum": {"$cond": [{"$eq": ["$detection.label", "Healthy"]}, 1, 0]}},
                    "avg_conf": {"$avg": "$detection.confidence"},
                }},
            ]
            async for doc in col.aggregate(pipeline):
                live_stats = sc.LiveStats(
                    total_predictions=doc.get("total", 0),
                    parkinson_count=doc.get("park_count", 0),
                    healthy_count=doc.get("health_count", 0),
                    avg_confidence=round(doc.get("avg_conf") or 0.0, 4),
                )
        except Exception as e:
            logger.warning(f"Dashboard DB query failed: {e}")

    # Top SHAP features from model metadata
    shap_features = [
        sc.ShapFeature(feature=f, value=0.0)
        for f in meta.get("shap_top_features", [])
    ]

    # Severity SHAP
    shap_sev_features = [
        sc.ShapFeature(feature=f, value=0.0)
        for f in ["subject_id", "test_time", "age", "sex", "motor_UPDRS"][:5]
    ]

    return sc.DashboardResponse(
        model_cards=model_cards,
        live_stats=live_stats,
        top_shap_features=shap_features,
        shap_severity_features=shap_sev_features,
    )


@app.get("/api/history", response_model=sc.HistoryResponse, tags=["Analytics"])
async def get_history(page: int = 1, page_size: int = 10):
    """Paginated prediction history from MongoDB."""
    await _ensure_db_ready()
    col = db_module.get_predictions_col()
    if col is None:
        return sc.HistoryResponse(items=[], total=0, page=page, page_size=page_size, total_pages=0)

    page = max(1, page)
    page_size = min(50, max(1, page_size))
    skip = (page - 1) * page_size

    try:
        total = await col.count_documents({})
        cursor = col.find({}, {
            "_id": 1, "filename": 1, "timestamp": 1,
            "detection.label": 1, "detection.confidence": 1,
            "severity.motor_updrs": 1, "severity.total_updrs": 1,
            "severity.severity_level": 1,
            "shap.top_features": 1, "processing_time_ms": 1,
        }).sort("timestamp", -1).skip(skip).limit(page_size)

        items = []
        async for doc in cursor:
            det = doc.get("detection") or {}
            sev = doc.get("severity") or {}
            shap = doc.get("shap") or {}
            top_feat = (shap.get("top_features") or [{}])
            items.append(sc.HistoryItem(
                prediction_id=str(doc["_id"]),
                filename=doc.get("filename", ""),
                timestamp=doc.get("timestamp", datetime.now(timezone.utc)),
                detection_label=det.get("label"),
                confidence=det.get("confidence"),
                motor_updrs=sev.get("motor_updrs"),
                total_updrs=sev.get("total_updrs"),
                severity_level=sev.get("severity_level"),
                shap_top_feature=(top_feat[0].get("feature") if top_feat else None),
                processing_time_ms=doc.get("processing_time_ms"),
            ))

        return sc.HistoryResponse(
            items=items,
            total=total,
            page=page,
            page_size=page_size,
            total_pages=math.ceil(total / page_size),
        )
    except Exception as e:
        logger.error(f"History query failed: {e}")
        raise HTTPException(status_code=500, detail="Failed to fetch history.")


@app.get("/api/stats", response_model=sc.StatsResponse, tags=["Analytics"])
async def get_stats():
    """Live aggregate statistics from MongoDB."""
    await _ensure_db_ready()
    col = db_module.get_predictions_col()
    if col is None:
        return sc.StatsResponse(
            total_predictions=0, parkinson_count=0, healthy_count=0,
            avg_confidence=0.0, avg_processing_time_ms=0.0,
            parkinson_pct=0.0, healthy_pct=0.0,
        )
    try:
        pipeline = [{"$group": {
            "_id": None,
            "total": {"$sum": 1},
            "park": {"$sum": {"$cond": [{"$eq": ["$detection.label", "Parkinson"]}, 1, 0]}},
            "healthy": {"$sum": {"$cond": [{"$eq": ["$detection.label", "Healthy"]}, 1, 0]}},
            "avg_conf": {"$avg": "$detection.confidence"},
            "avg_ms": {"$avg": "$processing_time_ms"},
        }}]
        doc = {}
        async for d in col.aggregate(pipeline):
            doc = d

        total = doc.get("total", 0)
        park = doc.get("park", 0)
        healthy = doc.get("healthy", 0)
        return sc.StatsResponse(
            total_predictions=total,
            parkinson_count=park,
            healthy_count=healthy,
            avg_confidence=round(doc.get("avg_conf") or 0.0, 4),
            avg_processing_time_ms=round(doc.get("avg_ms") or 0.0, 1),
            parkinson_pct=round(park / total * 100, 1) if total > 0 else 0.0,
            healthy_pct=round(healthy / total * 100, 1) if total > 0 else 0.0,
        )
    except Exception as e:
        logger.error(f"Stats query failed: {e}")
        raise HTTPException(status_code=500, detail="Failed to fetch stats.")


def _prediction_id_query(prediction_id: str) -> dict:
    """Build a MongoDB query matching string _id, prediction_id, or valid ObjectId."""
    clauses: list[dict] = [{"_id": prediction_id}, {"prediction_id": prediction_id}]
    try:
        from bson import ObjectId
        if ObjectId.is_valid(prediction_id):
            clauses.append({"_id": ObjectId(prediction_id)})
    except Exception:
        pass
    return {"$or": clauses}


@app.get("/api/shap-plot/{prediction_id}", tags=["Analytics"])
async def get_shap_plot(prediction_id: str):
    """Return the stored SHAP plot PNG for a given prediction_id."""
    await _ensure_db_ready()
    col = db_module.get_predictions_col()
    if col is None:
        raise HTTPException(status_code=503, detail="Database not connected.")

    doc = await col.find_one(_prediction_id_query(prediction_id), {"shap.plot_base64": 1})
    if not doc:
        raise HTTPException(status_code=404, detail="Prediction not found.")

    b64 = (doc.get("shap") or {}).get("plot_base64")
    if not b64:
        raise HTTPException(status_code=404, detail="No SHAP plot stored for this prediction.")

    img_bytes = base64.b64decode(b64)
    from fastapi.responses import Response
    return Response(content=img_bytes, media_type="image/png")


# ── Enhanced History with search/filter ──────────────────────────────────────

@app.get("/api/history/detail/{prediction_id}", tags=["Analytics"])
async def get_prediction_detail(prediction_id: str):
    """Return full prediction document by ID."""
    await _ensure_db_ready()
    col = db_module.get_predictions_col()
    if col is None:
        raise HTTPException(status_code=503, detail="Database not connected.")
    doc = await col.find_one(_prediction_id_query(prediction_id))
    if not doc:
        raise HTTPException(status_code=404, detail="Prediction not found.")
    doc["_id"] = str(doc["_id"])
    # Serialize datetime
    if "timestamp" in doc and hasattr(doc["timestamp"], "isoformat"):
        doc["timestamp"] = doc["timestamp"].isoformat()
    return JSONResponse(content=doc)


@app.delete("/api/history/{prediction_id}", tags=["Analytics"])
async def delete_prediction(prediction_id: str):
    """Delete a prediction record from MongoDB."""
    await _ensure_db_ready()
    col = db_module.get_predictions_col()
    if col is None:
        raise HTTPException(status_code=503, detail="Database not connected.")

    result = await col.delete_one(_prediction_id_query(prediction_id))
    if result.deleted_count == 0:
        raise HTTPException(status_code=404, detail="Prediction not found.")
    return JSONResponse(content={"message": "Deleted", "prediction_id": prediction_id})


@app.post("/api/history/delete-batch", tags=["Analytics"])
async def delete_predictions_batch(payload: dict):
    """Delete multiple prediction records from MongoDB."""
    await _ensure_db_ready()
    col = db_module.get_predictions_col()
    if col is None:
        raise HTTPException(status_code=503, detail="Database not connected.")
    ids = payload.get("ids", [])
    if not ids:
        return JSONResponse(content={"deleted": 0})
    
    or_clauses = [{"_id": {"$in": ids}}, {"prediction_id": {"$in": ids}}]
    try:
        from bson import ObjectId
        valid_objs = [ObjectId(i) for i in ids if ObjectId.is_valid(i)]
        if valid_objs:
            or_clauses.append({"_id": {"$in": valid_objs}})
    except Exception:
        pass

    result = await col.delete_many({"$or": or_clauses})
    return JSONResponse(content={"message": "Batch deleted", "deleted": result.deleted_count})


@app.get("/api/history-filtered", tags=["Analytics"])
async def get_history_filtered(
    page: int = 1,
    page_size: int = 10,
    search: Optional[str] = None,
    label: Optional[str] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
):
    """Paginated history with search (filename), label filter, and date range."""
    await _ensure_db_ready()
    col = db_module.get_predictions_col()
    if col is None:
        return {"items": [], "total": 0, "page": page, "page_size": page_size, "total_pages": 0}

    page = max(1, page)
    page_size = min(50, max(1, page_size))
    skip = (page - 1) * page_size

    # Build filter query
    query: dict = {}
    if search:
        query["filename"] = {"$regex": re.escape(search), "$options": "i"}
    if label and label in ("Parkinson", "Healthy", "Uncertain"):
        query["detection.label"] = label
    if date_from or date_to:
        ts_filter: dict = {}
        try:
            if date_from:
                ts_filter["$gte"] = datetime.fromisoformat(date_from).replace(tzinfo=timezone.utc)
            if date_to:
                ts_filter["$lte"] = datetime.fromisoformat(date_to).replace(tzinfo=timezone.utc)
            query["timestamp"] = ts_filter
        except ValueError:
            pass

    try:
        total = await col.count_documents(query)
        cursor = col.find(query, {
            "_id": 1, "filename": 1, "timestamp": 1,
            "detection.label": 1, "detection.confidence": 1,
            "detection.voice_quality": 1, "detection.is_uncertain": 1,
            "severity.motor_updrs": 1, "severity.total_updrs": 1,
            "severity.severity_level": 1, "severity.severity_score": 1,
            "shap.top_features": 1, "processing_time_ms": 1,
        }).sort("timestamp", -1).skip(skip).limit(page_size)

        items = []
        async for doc in cursor:
            det = doc.get("detection") or {}
            sev = doc.get("severity") or {}
            shap_d = doc.get("shap") or {}
            top_feat = shap_d.get("top_features") or []
            ts = doc.get("timestamp")
            items.append({
                "prediction_id": str(doc["_id"]),
                "filename": doc.get("filename", ""),
                "timestamp": ts.isoformat() if hasattr(ts, "isoformat") else str(ts),
                "detection_label": det.get("label"),
                "confidence": det.get("confidence"),
                "voice_quality": det.get("voice_quality"),
                "is_uncertain": det.get("is_uncertain", False),
                "motor_updrs": sev.get("motor_updrs"),
                "total_updrs": sev.get("total_updrs"),
                "severity_level": sev.get("severity_level"),
                "severity_score": sev.get("severity_score"),
                "shap_top_feature": top_feat[0].get("feature") if top_feat else None,
                "processing_time_ms": doc.get("processing_time_ms"),
            })

        return {
            "items": items,
            "total": total,
            "page": page,
            "page_size": page_size,
            "total_pages": math.ceil(total / page_size) if total > 0 else 0,
        }
    except Exception as e:
        logger.error(f"Filtered history query failed: {e}")
        raise HTTPException(status_code=500, detail="Failed to fetch history.")


@app.get("/api/activity", tags=["Analytics"])
async def get_activity(days: int = 30):
    """Return daily prediction counts for the past N days (for activity chart)."""
    await _ensure_db_ready()
    col = db_module.get_predictions_col()
    if col is None:
        return {"activity": []}
    try:
        from datetime import timedelta
        since = datetime.now(timezone.utc) - timedelta(days=days)
        pipeline = [
            {"$match": {"timestamp": {"$gte": since}}},
            {"$group": {
                "_id": {
                    "year": {"$year": "$timestamp"},
                    "month": {"$month": "$timestamp"},
                    "day": {"$dayOfMonth": "$timestamp"},
                },
                "count": {"$sum": 1},
                "parkinson": {"$sum": {"$cond": [{"$eq": ["$detection.label", "Parkinson"]}, 1, 0]}},
                "healthy": {"$sum": {"$cond": [{"$eq": ["$detection.label", "Healthy"]}, 1, 0]}},
            }},
            {"$sort": {"_id.year": 1, "_id.month": 1, "_id.day": 1}},
        ]
        result = []
        async for doc in col.aggregate(pipeline):
            d = doc["_id"]
            result.append({
                "date": f"{d['year']}-{d['month']:02d}-{d['day']:02d}",
                "count": doc["count"],
                "parkinson": doc["parkinson"],
                "healthy": doc["healthy"],
            })
        return {"activity": result}
    except Exception as e:
        logger.error(f"Activity query failed: {e}")
        return {"activity": []}


# ── Research Paper Data Endpoints ─────────────────────────────────────────────

@app.get("/api/models/performance", tags=["Research"])
async def get_model_performance():
    """
    Model performance data from the research paper (Table III).
    Labelled as reported held-out results — not live prediction results.
    """
    return JSONResponse(content={
        "source": "Research paper — Table III (held-out test set results)",
        "note": "D1 has no recoverable speaker IDs; record-level results cannot establish patient-independent generalization.",
        "models": [
            {"dataset": "D1", "dataset_name": "Voice WAV", "model": "LightGBM", "protocol": "Record-level",
             "accuracy": 0.9649, "f1": 0.9655, "recall": 1.000, "roc_auc": 0.9995, "is_primary": True},
            {"dataset": "D1", "dataset_name": "Voice WAV", "model": "Random Forest", "protocol": "Record-level",
             "accuracy": 0.9649, "f1": 0.9655, "recall": 1.000, "roc_auc": 0.9975, "is_primary": False},
            {"dataset": "D2", "dataset_name": "TQWT Speech", "model": "LightGBM", "protocol": "Speaker-disjoint",
             "accuracy": 0.8596, "f1": 0.9059, "recall": 0.951, "roc_auc": 0.9274, "is_primary": False},
            {"dataset": "D2", "dataset_name": "TQWT Speech", "model": "CatBoost", "protocol": "Speaker-disjoint",
             "accuracy": 0.7982, "f1": 0.8686, "recall": 0.938, "roc_auc": 0.8773, "is_primary": False},
            {"dataset": "D3a", "dataset_name": "UCI Parkinson's", "model": "SVM", "protocol": "Speaker-disjoint",
             "accuracy": 0.8000, "f1": 0.8889, "recall": 1.000, "roc_auc": 0.6319, "is_primary": False},
            {"dataset": "D3a", "dataset_name": "UCI Parkinson's", "model": "LightGBM", "protocol": "Speaker-disjoint",
             "accuracy": 0.7667, "f1": 0.8679, "recall": 0.958, "roc_auc": 0.4792, "is_primary": False},
            {"dataset": "D3a", "dataset_name": "UCI Parkinson's", "model": "XGBoost", "protocol": "Speaker-disjoint",
             "accuracy": 0.6333, "f1": 0.7755, "recall": 0.792, "roc_auc": 0.5972, "is_primary": False},
        ]
    })


@app.get("/api/explanations/global", tags=["Research"])
async def get_global_shap():
    """
    Global SHAP feature importance from the research paper.
    These are mean |SHAP| values averaged over the held-out D1 test set.
    Individual prediction SHAP values are computed live by /api/predict-full.
    """
    return JSONResponse(content={
        "source": "Research paper — global SHAP analysis on D1 test set",
        "note": "Mean absolute SHAP values represent average feature importance, not causation.",
        "features": [
            {"rank": 1, "feature": "mfcc_24_std", "display": "MFCC 24 Std", "mean_abs_shap": 1.958,
             "group": "MFCC", "description": "Standard deviation of 24th Mel-frequency cepstral coefficient — captures voice texture variation."},
            {"rank": 2, "feature": "mfcc_26_std", "display": "MFCC 26 Std", "mean_abs_shap": 1.206,
             "group": "MFCC", "description": "Std of 26th MFCC — related to spectral fine structure variability."},
            {"rank": 3, "feature": "mfcc_2_std", "display": "MFCC 2 Std", "mean_abs_shap": 0.963,
             "group": "MFCC", "description": "Std of 2nd MFCC — captures overall spectral shape variability."},
            {"rank": 4, "feature": "rms_std", "display": "RMS Energy Std", "mean_abs_shap": 0.812,
             "group": "Energy", "description": "Root-mean-square energy variability — reflects loudness instability (hypophonia)."},
            {"rank": 5, "feature": "mfcc_14_std", "display": "MFCC 14 Std", "mean_abs_shap": 0.703,
             "group": "MFCC", "description": "Std of 14th MFCC — mid-range spectral variability."},
            {"rank": 6, "feature": "jitter_local", "display": "Jitter (Local)", "mean_abs_shap": 0.196,
             "group": "Jitter", "description": "Cycle-to-cycle pitch period variation — a classic vocal tremor indicator in Parkinson's."},
        ]
    })


@app.get("/api/severity/evaluations", tags=["Research"])
async def get_severity_evaluations():
    """
    UPDRS regression evaluation data from the research paper (Table IV).
    Negative R² values indicate models do not generalize reliably to unseen subjects.
    """
    return JSONResponse(content={
        "source": "Research paper — Table IV (UPDRS regression, speaker-disjoint)",
        "note": (
            "Negative R² scores indicate the regression models do not yet achieve reliable "
            "generalization to unseen subjects on this dataset. "
            "The inference service uses a deterministic audio-proxy score when UPDRS inputs are unavailable — "
            "this proxy must NOT be interpreted as a clinical UPDRS score."
        ),
        "motor": [
            {"model": "Extra Trees", "mae": 7.25, "rmse": 8.72, "r2": -1.81},
            {"model": "XGBoost",     "mae": 7.96, "rmse": 8.72, "r2": -1.81},
            {"model": "LightGBM",    "mae": 8.01, "rmse": 9.09, "r2": -2.05},
            {"model": "Linear",      "mae": 9.20, "rmse": 10.41,"r2": -3.00},
        ],
        "total": [
            {"model": "LightGBM",     "mae": 7.22, "rmse": 9.06,  "r2": -2.33},
            {"model": "XGBoost",      "mae": 7.97, "rmse": 9.30,  "r2": -2.51},
            {"model": "Random Forest","mae": 8.98, "rmse": 11.70, "r2": -4.56},
            {"model": "Linear",       "mae": 11.81,"rmse": 12.94, "r2": -5.80},
        ]
    })


@app.get("/api/datasets", tags=["Research"])
async def get_datasets():
    """Dataset information from the research paper (Table I)."""
    return JSONResponse(content={
        "source": "Research paper — Table I",
        "datasets": [
            {
                "id": "D1", "name": "Voice WAV Dataset",
                "recordings": 1134, "speakers": None,
                "healthy_count": 574, "pd_count": 560,
                "target": "Binary (HC / PD)", "target_type": "detection",
                "purpose": "Primary detection model training & evaluation",
                "protocol": "Record-level (no recoverable speaker IDs)",
                "notes": "No speaker ID recovery possible; results cannot establish patient-independent generalization.",
                "model_used": "LightGBM (96.49% accuracy, AUC 0.9995)",
            },
            {
                "id": "D2", "name": "TQWT Speech Features",
                "recordings": 756, "speakers": 252,
                "healthy_count": 192, "pd_count": 564,
                "target": "Binary (HC / PD)", "target_type": "detection",
                "purpose": "Speaker-disjoint generalization benchmark",
                "protocol": "Speaker-disjoint cross-validation",
                "notes": "252 unique speakers; speaker-disjoint split ensures patient-independent evaluation.",
                "model_used": "LightGBM (85.96% accuracy, AUC 0.9274)",
            },
            {
                "id": "D3a", "name": "UCI Parkinson's Dataset",
                "recordings": 195, "speakers": 31,
                "healthy_count": 48, "pd_count": 147,
                "target": "Binary (HC / PD)", "target_type": "detection",
                "purpose": "Benchmark comparison against prior work",
                "protocol": "Speaker-disjoint (LOSO)",
                "notes": "Small dataset; SVM achieves 80% with 100% recall.",
                "model_used": "SVM (80.00%) / LightGBM (76.67%)",
            },
            {
                "id": "D3b", "name": "Parkinson's Telemonitoring",
                "recordings": 5875, "speakers": 42,
                "healthy_count": None, "pd_count": None,
                "target": "UPDRS Score (regression)", "target_type": "regression",
                "purpose": "Severity prediction (motor & total UPDRS)",
                "protocol": "Speaker-disjoint regression",
                "notes": "Negative R² values; models do not yet generalize reliably to unseen subjects.",
                "model_used": "LightGBM (Motor MAE: 7.25, Total MAE: 7.22)",
            },
        ]
    })


@app.get("/api/features", tags=["Research"])
async def get_features():
    """Feature engineering data from the research paper (Table II)."""
    return JSONResponse(content={
        "source": "Research paper — Table II",
        "total_raw": 220,
        "total_non_degenerate": 219,
        "total_selected": 50,
        "selection_method": "Mutual Information (top 50 from 219)",
        "feature_groups": [
            {"group": "MFCC", "count": 160, "description": "40 coefficients × mean + std + delta + delta-delta. Capture vocal tract shape and articulatory precision."},
            {"group": "Chroma", "count": 24, "description": "12 pitch classes × mean + std. Represent harmonic content and pitch stability."},
            {"group": "Spectral Centroid / Bandwidth / Roll-off", "count": 6, "description": "Mean + std for each. Capture spectral brightness, spread, and energy concentration."},
            {"group": "Spectral Contrast", "count": 7, "description": "7 sub-bands. Measures the difference between spectral peaks and valleys."},
            {"group": "Spectral Flatness", "count": 1, "description": "Single value. Distinguishes tonal voice from noisy, breathy speech."},
            {"group": "RMS / ZCR", "count": 4, "description": "Energy (mean + std) and zero-crossing rate (mean + std). Quantify loudness and speech rate."},
            {"group": "Mel Spectrogram", "count": 3, "description": "Mean, std, and skewness of 64-band log mel-spectrogram. Capture overall spectral texture."},
            {"group": "pYIN F0", "count": 3, "description": "Mean, std, and voiced fraction. Pitch estimation via probabilistic YIN algorithm."},
            {"group": "Praat F0", "count": 2, "description": "Mean and std of fundamental frequency via Praat/Parselmouth."},
            {"group": "Jitter", "count": 3, "description": "Local, RAP, PPQ5. Cycle-to-cycle pitch period variation — key Parkinson's tremor indicator."},
            {"group": "Shimmer", "count": 3, "description": "Local, APQ3, APQ5. Amplitude variation between consecutive cycles — hypophonia marker."},
            {"group": "HNR", "count": 1, "description": "Harmonics-to-Noise Ratio. Measures voice breathiness and hoarseness."},
            {"group": "Formants", "count": 3, "description": "F1, F2, F3 mean frequencies. Reflect vocal tract resonance and articulation quality."},
        ]
    })

