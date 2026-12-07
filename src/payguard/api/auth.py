from __future__ import annotations

from datetime import timedelta
import hashlib
import hmac
import secrets

from fastapi import Cookie, Header, HTTPException, Request

from payguard.domain.exceptions import PayGuardError
from payguard.domain.models import utc_now
from payguard.storage.sqlite_store import SQLiteStore


class AuthService:
    """SQLite-backed authentication with PBKDF2 password hashing and static seed user."""

    DEFAULT_USERNAME = "test1"
    DEFAULT_PASSWORD = "test123"
    SESSION_TTL_HOURS = 24

    def __init__(self, store: SQLiteStore) -> None:
        self._store = store
        self.ensure_default_user()

    @staticmethod
    def _hash_password(password: str, salt_hex: str) -> str:
        digest = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            bytes.fromhex(salt_hex),
            100_000,
        )
        return digest.hex()

    def ensure_default_user(self) -> None:
        """Seed the static default user (test1 / test123) if absent."""
        if self._store.get_user(self.DEFAULT_USERNAME) is None:
            salt = secrets.token_hex(16)
            pwd_hash = self._hash_password(self.DEFAULT_PASSWORD, salt)
            self._store.create_user(self.DEFAULT_USERNAME, pwd_hash, salt, role="admin")

    def register(self, username: str, password: str) -> tuple[str, str]:
        """Create a persistent user account and return (username, session_token)."""
        clean_user = username.strip()
        if len(clean_user) < 3:
            raise PayGuardError(
                "Username must be at least 3 characters.",
                code="INVALID_USERNAME",
                http_status=422,
            )
        if len(password) < 4:
            raise PayGuardError(
                "Password must be at least 4 characters.",
                code="INVALID_PASSWORD",
                http_status=422,
            )

        salt = secrets.token_hex(16)
        pwd_hash = self._hash_password(password, salt)
        created = self._store.create_user(clean_user, pwd_hash, salt, role="analyst")
        if not created:
            raise PayGuardError(
                f"User '{clean_user}' already exists.",
                code="USER_ALREADY_EXISTS",
                http_status=409,
            )

        token = self._issue_session(clean_user)
        return clean_user, token

    def login(self, username: str, password: str) -> tuple[str, str]:
        """Verify user credentials in constant time and issue a persistent session token."""
        clean_user = username.strip()
        record = self._store.get_user(clean_user)
        if record is None:
            raise PayGuardError(
                "Invalid username or password.",
                code="INVALID_CREDENTIALS",
                http_status=401,
            )

        candidate_hash = self._hash_password(password, record["salt"])
        if not hmac.compare_digest(candidate_hash, record["password_hash"]):
            raise PayGuardError(
                "Invalid username or password.",
                code="INVALID_CREDENTIALS",
                http_status=401,
            )

        token = self._issue_session(clean_user)
        return clean_user, token

    def _issue_session(self, username: str) -> str:
        token = secrets.token_urlsafe(32)
        expires_at = utc_now() + timedelta(hours=self.SESSION_TTL_HOURS)
        self._store.create_session(token, username, expires_at)
        return token

    def verify_token(self, token: str | None) -> str | None:
        if not token:
            return None
        return self._store.get_session_username(token)

    def logout(self, token: str | None) -> None:
        if token:
            self._store.delete_session(token)


def extract_session_token(
    authorization: str | None = Header(default=None),
    pg_session: str | None = Cookie(default=None),
) -> str | None:
    """Extract Bearer token or pg_session cookie."""
    if authorization and authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    if pg_session:
        return pg_session.strip()
    return None


def require_auth(
    request: Request,
    authorization: str | None = Header(default=None),
    pg_session: str | None = Cookie(default=None),
) -> str:
    """FastAPI dependency enforcing authenticated access on protected routes."""
    token = extract_session_token(authorization=authorization, pg_session=pg_session)
    username = request.app.state.container.auth.verify_token(token)
    if username is None:
        raise HTTPException(status_code=401, detail="Authentication required.")
    return username
