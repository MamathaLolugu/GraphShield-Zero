"""Authentication & Bearer token (HS256 JWT) security for GraphShield-Zero."""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from typing import Any, Dict, Optional, Set

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from pydantic import BaseModel

from app.config import CFG

router = APIRouter()
_oauth2_scheme = OAuth2PasswordBearer(
    tokenUrl="/api/v1/auth/token",
    scheme_name="AnalystEmailAuth",
    description="Sign in with your analyst email (analyst@graphshield.local) and password (graphshield). Leave Client credentials blank.",
    auto_error=False,
)

_TOKEN_TTL_SECONDS = int(os.environ.get("GRAPHSHIELD_TOKEN_TTL_SECONDS", "86400"))
_DEFAULT_USERNAME = os.environ.get("GRAPHSHIELD_AUTH_USERNAME", "analyst@graphshield.local")
_DEFAULT_PASSWORD = os.environ.get("GRAPHSHIELD_AUTH_PASSWORD", "graphshield")
_PASSWORD_HASH = hashlib.sha256(_DEFAULT_PASSWORD.encode("utf-8")).hexdigest()
_REVOKED_JTIS: Set[str] = set()


def _load_or_create_secret() -> bytes:
    """Return signing secret from env or a persisted local secret file."""
    env_secret = os.environ.get("GRAPHSHIELD_SECRET_KEY")
    if env_secret:
        return env_secret.encode("utf-8")

    secret_path = CFG.log_dir / ".auth_secret"
    if secret_path.exists():
        stored = secret_path.read_text(encoding="utf-8").strip()
        if stored:
            return stored.encode("utf-8")

    generated = secrets.token_hex(32)
    secret_path.parent.mkdir(parents=True, exist_ok=True)
    secret_path.write_text(generated, encoding="utf-8")
    return generated.encode("utf-8")


_SIGNING_SECRET = _load_or_create_secret()


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(segment: str) -> bytes:
    padding = "=" * (-len(segment) % 4)
    return base64.urlsafe_b64decode(segment + padding)


def create_access_token(username: str, role: str = "SOC Analyst") -> tuple[str, int]:
    """Create a signed HS256 JWT access token and return (token, expires_in)."""
    now = int(time.time())
    header = {"alg": "HS256", "typ": "JWT"}
    payload = {
        "sub": username,
        "role": role,
        "iat": now,
        "exp": now + _TOKEN_TTL_SECONDS,
        "jti": secrets.token_hex(12),
    }
    signing_input = (
        f"{_b64url_encode(json.dumps(header, separators=(',', ':')).encode('utf-8'))}."
        f"{_b64url_encode(json.dumps(payload, separators=(',', ':')).encode('utf-8'))}"
    )
    signature = hmac.new(
        _SIGNING_SECRET, signing_input.encode("ascii"), hashlib.sha256
    ).digest()
    return f"{signing_input}.{_b64url_encode(signature)}", _TOKEN_TTL_SECONDS


def verify_access_token(token: str) -> Dict[str, Any]:
    """Decode and validate an HS256 JWT token, raising 401 if invalid/expired."""
    unauthorized = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or expired authentication token.",
        headers={"WWW-Authenticate": "Bearer"},
    )
    parts = token.split(".")
    if len(parts) != 3:
        raise unauthorized

    header_b64, payload_b64, sig_b64 = parts
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    expected_sig = hmac.new(_SIGNING_SECRET, signing_input, hashlib.sha256).digest()

    try:
        actual_sig = _b64url_decode(sig_b64)
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
    except Exception:
        raise unauthorized

    if not hmac.compare_digest(actual_sig, expected_sig):
        raise unauthorized

    if int(payload.get("exp", 0)) < int(time.time()):
        raise unauthorized

    jti = payload.get("jti")
    if jti and jti in _REVOKED_JTIS:
        raise unauthorized

    if not payload.get("sub"):
        raise unauthorized

    return payload


def require_auth(
    token: Optional[str] = Depends(_oauth2_scheme),
) -> Dict[str, Any]:
    """FastAPI dependency enforcing valid Bearer token authentication."""
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Provide a Bearer token.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return verify_access_token(token)


def _verify_credentials(username: Optional[str], password: str) -> bool:
    accepted_users = {_DEFAULT_USERNAME.lower(), "analyst"}
    candidate_user = (username or _DEFAULT_USERNAME).strip().lower()
    if candidate_user not in accepted_users:
        return False

    pw_digest = hashlib.sha256(password.encode("utf-8")).hexdigest()
    return hmac.compare_digest(pw_digest, _PASSWORD_HASH)


class LoginRequest(BaseModel):
    username: Optional[str] = "analyst@graphshield.local"
    password: str


class UserProfile(BaseModel):
    username: str
    role: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int
    user: UserProfile


def _issue_token_response(username: Optional[str], password: str) -> TokenResponse:
    """Validate credentials and build a TokenResponse for JSON or OAuth2 form login."""
    if not _verify_credentials(username, password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid analyst email or access code.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    canonical_user = _DEFAULT_USERNAME
    token, expires_in = create_access_token(canonical_user)
    return TokenResponse(
        access_token=token,
        expires_in=expires_in,
        user=UserProfile(username=canonical_user, role="SOC Analyst"),
    )


@router.post("/auth/token", response_model=TokenResponse)
async def login_oauth2_form(form_data: OAuth2PasswordRequestForm = Depends()):
    """OAuth2 form-data login endpoint used by Swagger UI Authorize modal (email + password)."""
    return _issue_token_response(form_data.username, form_data.password)


@router.post("/auth/login", response_model=TokenResponse)
async def login(req: LoginRequest):
    """Authenticate analyst credentials and issue a signed Bearer JWT."""
    return _issue_token_response(req.username, req.password)


@router.get("/auth/me")
async def get_current_user(claims: Dict[str, Any] = Depends(require_auth)):
    """Return profile information for the currently authenticated analyst."""
    return {
        "username": claims["sub"],
        "role": claims.get("role", "SOC Analyst"),
        "expires_at": claims["exp"],
    }


@router.post("/auth/logout")
async def logout(claims: Dict[str, Any] = Depends(require_auth)):
    """Revoke the current access token."""
    jti = claims.get("jti")
    if jti:
        _REVOKED_JTIS.add(jti)
    return {"status": "logged_out"}
