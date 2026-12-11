"""Authentication, password hashing and device-key verification."""
from __future__ import annotations

import base64
import hashlib
import hmac
import os
import secrets
import time
from typing import Optional

from jose import JWTError, jwt

ALGORITHM = "HS256"
TOKEN_TTL_SECONDS = int(os.environ.get("IPMS_TOKEN_TTL", 30 * 60))
MAX_FAILED_LOGINS = 5
LOCKOUT_SECONDS = 5 * 60
PBKDF2_ITERATIONS = 240_000

_SECRET = os.environ.get("IPMS_SECRET") or secrets.token_urlsafe(48)
if not os.environ.get("IPMS_SECRET"):
    # Random per-process secret: safe default, tokens simply expire on restart.
    pass


def hash_password(password: str, salt: Optional[bytes] = None) -> str:
    salt = salt or os.urandom(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, PBKDF2_ITERATIONS)
    return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${base64.b64encode(salt).decode()}${base64.b64encode(dk).decode()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        _, iters, salt_b64, dk_b64 = stored.split("$")
        salt = base64.b64decode(salt_b64)
        dk = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, int(iters))
        return hmac.compare_digest(dk, base64.b64decode(dk_b64))
    except Exception:
        return False


def password_problems(password: str) -> list[str]:
    p = []
    if len(password) < 10:
        p.append("Password must be at least 10 characters")
    if password.lower() == password or password.upper() == password:
        p.append("Password must mix upper and lower case")
    if not any(ch.isdigit() for ch in password):
        p.append("Password must contain a digit")
    return p


def create_token(username: str, role: str, patient_id: Optional[str] = None) -> str:
    now = int(time.time())
    claims = {"sub": username, "role": role, "pid": patient_id, "iat": now, "exp": now + TOKEN_TTL_SECONDS}
    return jwt.encode(claims, _SECRET, algorithm=ALGORITHM)


def decode_token(token: str) -> Optional[dict]:
    try:
        return jwt.decode(token, _SECRET, algorithms=[ALGORITHM])
    except JWTError:
        return None


def hash_device_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def verify_device_key(key: str, stored_hash: str) -> bool:
    return hmac.compare_digest(hash_device_key(key), stored_hash)
