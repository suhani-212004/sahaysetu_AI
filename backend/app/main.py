from contextlib import asynccontextmanager
import logging
import re
import time
import uuid

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.config import settings
from app.db import init_db
from app.routers import analytics, auth, drafts, inquiries, tools

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("collegeflow.api")

_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")

@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    if not settings.ADMIN_PASSWORD:
        logger.warning(
            "ADMIN_PASSWORD is not set — all protected endpoints will fail closed with 503 until configured."
        )
    yield


app = FastAPI(title="CollegeFlow AI", version="0.3.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_methods=["GET", "POST", "PATCH", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-Request-ID"],
    expose_headers=["X-Request-ID", "Retry-After"],
)


def _request_id(request: Request) -> str:
    return getattr(request.state, "request_id", "") or "unknown"


def _error_response(request: Request, status_code: int, code: str, message: str, headers: dict | None = None):
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "code": code,
                "message": message,
                "request_id": _request_id(request),
            }
        },
        headers=headers,
    )


@app.middleware("http")
async def request_id_and_logging_middleware(request: Request, call_next):
    inbound = request.headers.get("X-Request-ID", "").strip()
    req_id = inbound if _REQUEST_ID_RE.match(inbound) else uuid.uuid4().hex
    request.state.request_id = req_id
    t0 = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        logger.exception("Unhandled error request_id=%s path=%s", req_id, request.url.path)
        response = _error_response(request, 500, "internal_error", "Internal server error")
    duration_ms = int((time.perf_counter() - t0) * 1000)
    response.headers["X-Request-ID"] = req_id
    logger.info(
        "request_id=%s method=%s path=%s status=%s duration_ms=%d",
        req_id,
        request.method,
        request.url.path,
        response.status_code,
        duration_ms,
    )
    return response


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    return _error_response(
        request,
        exc.status_code,
        f"http_{exc.status_code}",
        str(exc.detail),
        headers=dict(exc.headers) if exc.headers else None,
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    parts = []
    for err in exc.errors()[:5]:
        loc = ".".join(str(x) for x in err.get("loc", []))
        parts.append(f"{loc}: {err.get('msg', 'invalid')}")
    message = "; ".join(parts) or "Invalid request payload"
    return _error_response(request, 422, "validation_error", message)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, _exc: Exception):
    logger.exception("Unhandled exception request_id=%s path=%s", _request_id(request), request.url.path)
    return _error_response(request, 500, "internal_error", "Internal server error")


app.include_router(auth.router)
app.include_router(inquiries.router)
app.include_router(drafts.router)
app.include_router(analytics.router)
app.include_router(tools.router)


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "llm_provider": settings.LLM_PROVIDER,
        "model": settings.GROQ_MODEL,
        "classify_model": settings.GROQ_MODEL,
        "draft_model": settings.GROQ_MODEL,
        "agent_enabled": settings.AGENT_ENABLED,
        "rag_provider": settings.RAG_PROVIDER,
        "auth_configured": bool(settings.ADMIN_PASSWORD),
    }


if settings.FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=str(settings.FRONTEND_DIST), html=True), name="frontend")
