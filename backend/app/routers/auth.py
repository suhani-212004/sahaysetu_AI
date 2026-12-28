from fastapi import APIRouter, Depends, HTTPException, Request

from app.auth import authenticate_admin, format_expiry, require_admin
from app.config import settings
from app.rate_limit import SlidingWindowRateLimiter, get_client_ip
from app.schemas import LoginRequest

router = APIRouter(prefix="/api/auth", tags=["auth"])
login_limiter = SlidingWindowRateLimiter(max_requests=settings.RATE_LIMIT_LOGIN_PER_MIN, window_seconds=60.0)


@router.post("/login")
def login(payload: LoginRequest, request: Request):
    client_ip = get_client_ip(request, settings.TRUST_PROXY_HEADERS)
    allowed, retry_after = login_limiter.allow(f"login:{client_ip}")
    if not allowed:
        raise HTTPException(
            429,
            f"Too many login attempts. Retry after {retry_after}s.",
            headers={"Retry-After": str(retry_after)},
        )
    token, exp = authenticate_admin(payload.username, payload.password)
    return {
        "access_token": token,
        "token_type": "bearer",
        "username": settings.ADMIN_USERNAME,
        "role": "admin",
        "expires_at": format_expiry(exp),
    }


@router.get("/me")
def me(admin: str = Depends(require_admin)):
    return {"username": admin, "role": "admin"}
