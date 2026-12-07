from __future__ import annotations

import hashlib
import json
from typing import Any

from payguard.domain.exceptions import (
    ConcurrentRequestInFlightError,
    IdempotencyConflictError,
)
from payguard.domain.models import utc_now
from payguard.storage.sqlite_store import SQLiteStore


class IdempotencyManager:
    """Persistent idempotency guard with canonical SHA-256 payload fingerprinting."""

    def __init__(self, store: SQLiteStore) -> None:
        self._store = store

    @staticmethod
    def fingerprint(payload: dict[str, Any]) -> str:
        """Compute deterministic hash regardless of dict key insertion order."""
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def acquire_or_replay(
        self, key: str, payload: dict[str, Any]
    ) -> tuple[bool, dict[str, Any] | None]:
        """Acquire an in-flight lease or return cached response for an exact retry."""
        if not key.strip():
            raise IdempotencyConflictError("Idempotency-Key must be non-empty.")

        req_hash = self.fingerprint(payload)
        now = utc_now().isoformat()

        with self._store.transaction() as cur:
            row = cur.execute(
                "SELECT request_hash, in_flight, response_json FROM idempotency_records WHERE idem_key = ?",
                (key,),
            ).fetchone()

            if row is None:
                cur.execute(
                    """
                    INSERT INTO idempotency_records (idem_key, request_hash, in_flight, response_json, created_at, updated_at)
                    VALUES (?, ?, 1, NULL, ?, ?)
                    """,
                    (key, req_hash, now, now),
                )
                return False, None

            if row["request_hash"] != req_hash:
                raise IdempotencyConflictError(
                    f"Idempotency key '{key}' reused with a different request payload."
                )
            if int(row["in_flight"]) == 1:
                raise ConcurrentRequestInFlightError(
                    f"Request with idempotency key '{key}' is currently in flight."
                )

            cached = json.loads(row["response_json"]) if row["response_json"] else None
            return True, cached

    def complete(self, key: str, response: dict[str, Any]) -> None:
        """Persist final response and release the in-flight lease."""
        now = utc_now().isoformat()
        with self._store.transaction() as cur:
            cur.execute(
                """
                UPDATE idempotency_records
                SET in_flight = 0, response_json = ?, updated_at = ?
                WHERE idem_key = ?
                """,
                (json.dumps(response, default=str), now, key),
            )

    def abort(self, key: str) -> None:
        """Delete lease on transient failure so client can safely retry with same key."""
        with self._store.transaction() as cur:
            cur.execute("DELETE FROM idempotency_records WHERE idem_key = ?", (key,))
