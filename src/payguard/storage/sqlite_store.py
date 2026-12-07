from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
import json
import sqlite3
import threading
from typing import Any, Iterator

from payguard.domain.models import (
    Account,
    AuditTrace,
    Currency,
    DisputeCase,
    EntryDirection,
    LedgerEntry,
    PaymentOrder,
    PaymentStatus,
    PSPWebhookEvent,
    RiskAction,
    utc_now,
)


class SQLiteStore:
    """Thread-safe ACID SQLite storage backing ledger, idempotency, outbox, and traces."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            if self._db_path != ":memory:":
                cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute("PRAGMA foreign_keys=ON;")
            cur.executescript(
                """
                CREATE TABLE IF NOT EXISTS accounts (
                    account_id TEXT PRIMARY KEY,
                    currency TEXT NOT NULL,
                    balance_cents INTEGER NOT NULL,
                    allow_negative INTEGER NOT NULL DEFAULT 0,
                    version INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS ledger_entries (
                    entry_id TEXT PRIMARY KEY,
                    tx_id TEXT NOT NULL,
                    account_id TEXT NOT NULL REFERENCES accounts(account_id),
                    direction TEXT NOT NULL CHECK(direction IN ('DEBIT', 'CREDIT')),
                    amount_cents INTEGER NOT NULL CHECK(amount_cents > 0),
                    currency TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE(tx_id, account_id, direction)
                );

                CREATE INDEX IF NOT EXISTS idx_ledger_tx ON ledger_entries(tx_id);
                CREATE INDEX IF NOT EXISTS idx_ledger_account ON ledger_entries(account_id);

                CREATE TABLE IF NOT EXISTS idempotency_records (
                    idem_key TEXT PRIMARY KEY,
                    request_hash TEXT NOT NULL,
                    in_flight INTEGER NOT NULL,
                    response_json TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS payment_orders (
                    tx_id TEXT PRIMARY KEY,
                    idempotency_key TEXT UNIQUE NOT NULL,
                    payer_account_id TEXT NOT NULL,
                    merchant_account_id TEXT NOT NULL,
                    amount_cents INTEGER NOT NULL CHECK(amount_cents > 0),
                    currency TEXT NOT NULL,
                    status TEXT NOT NULL,
                    psp_provider TEXT,
                    psp_reference TEXT,
                    risk_score REAL NOT NULL DEFAULT 0.0,
                    risk_action TEXT NOT NULL DEFAULT 'ALLOW',
                    trace_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS outbox_events (
                    event_id TEXT PRIMARY KEY,
                    tx_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'PENDING',
                    created_at TEXT NOT NULL,
                    published_at TEXT
                );

                CREATE TABLE IF NOT EXISTS psp_webhooks (
                    webhook_id TEXT PRIMARY KEY,
                    tx_id TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    reported_amount_cents INTEGER NOT NULL,
                    currency TEXT NOT NULL,
                    received_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS disputes (
                    dispute_id TEXT PRIMARY KEY,
                    tx_id TEXT UNIQUE NOT NULL,
                    reason_code TEXT NOT NULL,
                    customer_claim TEXT NOT NULL,
                    merchant_note TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS audit_traces (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    trace_id TEXT NOT NULL,
                    tx_id TEXT,
                    stage TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS users (
                    username TEXT PRIMARY KEY,
                    password_hash TEXT NOT NULL,
                    salt TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT 'analyst',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sessions (
                    token TEXT PRIMARY KEY,
                    username TEXT NOT NULL REFERENCES users(username) ON DELETE CASCADE,
                    created_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL
                );
                """
            )

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Cursor]:
        """Execute statements atomically inside a serialized BEGIN IMMEDIATE transaction."""
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                yield cur
            except Exception:
                cur.execute("ROLLBACK")
                raise
            else:
                cur.execute("COMMIT")

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @staticmethod
    def _row_to_account(row: sqlite3.Row) -> Account:
        return Account(
            account_id=row["account_id"],
            currency=Currency(row["currency"]),
            balance_cents=int(row["balance_cents"]),
            allow_negative=bool(row["allow_negative"]),
            version=int(row["version"]),
            created_at=datetime.fromisoformat(row["created_at"]),
        )

    @staticmethod
    def _row_to_entry(row: sqlite3.Row) -> LedgerEntry:
        return LedgerEntry(
            entry_id=row["entry_id"],
            tx_id=row["tx_id"],
            account_id=row["account_id"],
            direction=EntryDirection(row["direction"]),
            amount_cents=int(row["amount_cents"]),
            currency=Currency(row["currency"]),
            created_at=datetime.fromisoformat(row["created_at"]),
        )

    @staticmethod
    def _row_to_order(row: sqlite3.Row) -> PaymentOrder:
        return PaymentOrder(
            tx_id=row["tx_id"],
            idempotency_key=row["idempotency_key"],
            payer_account_id=row["payer_account_id"],
            merchant_account_id=row["merchant_account_id"],
            amount_cents=int(row["amount_cents"]),
            currency=Currency(row["currency"]),
            status=PaymentStatus(row["status"]),
            psp_provider=row["psp_provider"],
            psp_reference=row["psp_reference"],
            risk_score=float(row["risk_score"]),
            risk_action=RiskAction(row["risk_action"]),
            trace_id=row["trace_id"],
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )

    def get_account(self, account_id: str) -> Account | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM accounts WHERE account_id = ?", (account_id,)
            ).fetchone()
            return self._row_to_account(row) if row is not None else None

    def list_accounts(self) -> list[Account]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM accounts ORDER BY account_id").fetchall()
            return [self._row_to_account(r) for r in rows]

    def get_ledger_entries_for_tx(self, tx_id: str) -> list[LedgerEntry]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM ledger_entries WHERE tx_id = ? ORDER BY direction DESC, entry_id",
                (tx_id,),
            ).fetchall()
            return [self._row_to_entry(r) for r in rows]

    def get_ledger_entries_for_account(self, account_id: str) -> list[LedgerEntry]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM ledger_entries WHERE account_id = ? ORDER BY created_at, entry_id",
                (account_id,),
            ).fetchall()
            return [self._row_to_entry(r) for r in rows]

    def get_unbalanced_tx_ids(self) -> list[str]:
        """Return any transaction IDs whose debits do not equal credits."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT tx_id,
                       SUM(CASE WHEN direction = 'DEBIT' THEN amount_cents ELSE 0 END) AS debits,
                       SUM(CASE WHEN direction = 'CREDIT' THEN amount_cents ELSE 0 END) AS credits
                FROM ledger_entries
                GROUP BY tx_id
                HAVING debits != credits
                """
            ).fetchall()
            return [str(r["tx_id"]) for r in rows]

    def save_payment_order(self, order: PaymentOrder) -> None:
        with self.transaction() as cur:
            cur.execute(
                """
                INSERT INTO payment_orders (
                    tx_id, idempotency_key, payer_account_id, merchant_account_id,
                    amount_cents, currency, status, psp_provider, psp_reference,
                    risk_score, risk_action, trace_id, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(tx_id) DO UPDATE SET
                    status = excluded.status,
                    psp_provider = excluded.psp_provider,
                    psp_reference = excluded.psp_reference,
                    risk_score = excluded.risk_score,
                    risk_action = excluded.risk_action,
                    updated_at = excluded.updated_at
                """,
                (
                    order.tx_id,
                    order.idempotency_key,
                    order.payer_account_id,
                    order.merchant_account_id,
                    order.amount_cents,
                    order.currency.value,
                    order.status.value,
                    order.psp_provider,
                    order.psp_reference,
                    order.risk_score,
                    order.risk_action.value,
                    order.trace_id,
                    order.created_at.isoformat(),
                    order.updated_at.isoformat(),
                ),
            )

    def get_payment_order(self, tx_id: str) -> PaymentOrder | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM payment_orders WHERE tx_id = ?", (tx_id,)
            ).fetchone()
            return self._row_to_order(row) if row is not None else None

    def list_payment_orders(self) -> list[PaymentOrder]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM payment_orders ORDER BY created_at"
            ).fetchall()
            return [self._row_to_order(r) for r in rows]

    def add_outbox_event(
        self, event_id: str, tx_id: str, event_type: str, payload: dict[str, Any]
    ) -> None:
        now = utc_now().isoformat()
        with self.transaction() as cur:
            cur.execute(
                """
                INSERT INTO outbox_events (event_id, tx_id, event_type, payload_json, status, created_at)
                VALUES (?, ?, ?, ?, 'PENDING', ?)
                """,
                (event_id, tx_id, event_type, json.dumps(payload), now),
            )

    def fetch_pending_outbox_events(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM outbox_events WHERE status = 'PENDING' ORDER BY created_at"
            ).fetchall()
            return [
                {
                    "event_id": r["event_id"],
                    "tx_id": r["tx_id"],
                    "event_type": r["event_type"],
                    "payload": json.loads(r["payload_json"]),
                    "created_at": r["created_at"],
                }
                for r in rows
            ]

    def mark_outbox_published(self, event_id: str) -> None:
        with self.transaction() as cur:
            cur.execute(
                "UPDATE outbox_events SET status = 'PUBLISHED', published_at = ? WHERE event_id = ?",
                (utc_now().isoformat(), event_id),
            )

    def record_webhook(self, event: PSPWebhookEvent) -> bool:
        """Persist webhook idempotently. Returns True if newly inserted, False if duplicate."""
        with self.transaction() as cur:
            existing = cur.execute(
                "SELECT 1 FROM psp_webhooks WHERE webhook_id = ?", (event.webhook_id,)
            ).fetchone()
            if existing is not None:
                return False
            cur.execute(
                """
                INSERT INTO psp_webhooks (
                    webhook_id, tx_id, provider, event_type, reported_amount_cents, currency, received_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.webhook_id,
                    event.tx_id,
                    event.provider,
                    event.event_type,
                    event.reported_amount_cents,
                    event.currency.value,
                    event.received_at.isoformat(),
                ),
            )
            return True

    def get_webhooks_for_tx(self, tx_id: str) -> list[PSPWebhookEvent]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM psp_webhooks WHERE tx_id = ? ORDER BY received_at", (tx_id,)
            ).fetchall()
            return [
                PSPWebhookEvent(
                    webhook_id=r["webhook_id"],
                    tx_id=r["tx_id"],
                    provider=r["provider"],
                    event_type=r["event_type"],
                    reported_amount_cents=int(r["reported_amount_cents"]),
                    currency=Currency(r["currency"]),
                    received_at=datetime.fromisoformat(r["received_at"]),
                )
                for r in rows
            ]

    def save_dispute(self, dispute: DisputeCase) -> None:
        with self.transaction() as cur:
            cur.execute(
                """
                INSERT INTO disputes (
                    dispute_id, tx_id, reason_code, customer_claim, merchant_note, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(tx_id) DO UPDATE SET
                    reason_code = excluded.reason_code,
                    customer_claim = excluded.customer_claim,
                    merchant_note = excluded.merchant_note,
                    status = excluded.status
                """,
                (
                    dispute.dispute_id,
                    dispute.tx_id,
                    dispute.reason_code,
                    dispute.customer_claim,
                    dispute.merchant_note,
                    dispute.status,
                    dispute.created_at.isoformat(),
                ),
            )

    def get_dispute_by_tx(self, tx_id: str) -> DisputeCase | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM disputes WHERE tx_id = ?", (tx_id,)
            ).fetchone()
            if row is None:
                return None
            return DisputeCase(
                dispute_id=row["dispute_id"],
                tx_id=row["tx_id"],
                reason_code=row["reason_code"],
                customer_claim=row["customer_claim"],
                merchant_note=row["merchant_note"],
                status=row["status"],
                created_at=datetime.fromisoformat(row["created_at"]),
            )

    def append_trace(self, trace_id: str, stage: str, payload: dict[str, Any], tx_id: str | None = None) -> None:
        with self.transaction() as cur:
            cur.execute(
                """
                INSERT INTO audit_traces (trace_id, tx_id, stage, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (trace_id, tx_id, stage, json.dumps(payload, default=str), utc_now().isoformat()),
            )

    def get_traces(self, trace_id: str) -> list[AuditTrace]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM audit_traces WHERE trace_id = ? ORDER BY seq", (trace_id,)
            ).fetchall()
            return [
                AuditTrace(
                    trace_id=r["trace_id"],
                    tx_id=r["tx_id"],
                    stage=r["stage"],
                    payload=json.loads(r["payload_json"]),
                    created_at=datetime.fromisoformat(r["created_at"]),
                )
                for r in rows
            ]


    def create_user(self, username: str, password_hash: str, salt: str, role: str = "analyst") -> bool:
        """Persist a new user; returns False if username already exists."""
        with self.transaction() as cur:
            existing = cur.execute(
                "SELECT 1 FROM users WHERE username = ?", (username,)
            ).fetchone()
            if existing is not None:
                return False
            cur.execute(
                """
                INSERT INTO users (username, password_hash, salt, role, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (username, password_hash, salt, role, utc_now().isoformat()),
            )
            return True

    def get_user(self, username: str) -> dict[str, str] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT username, password_hash, salt, role, created_at FROM users WHERE username = ?",
                (username,),
            ).fetchone()
            if row is None:
                return None
            return {
                "username": str(row["username"]),
                "password_hash": str(row["password_hash"]),
                "salt": str(row["salt"]),
                "role": str(row["role"]),
                "created_at": str(row["created_at"]),
            }

    def create_session(self, token: str, username: str, expires_at: datetime) -> None:
        with self.transaction() as cur:
            cur.execute(
                """
                INSERT INTO sessions (token, username, created_at, expires_at)
                VALUES (?, ?, ?, ?)
                """,
                (token, username, utc_now().isoformat(), expires_at.isoformat()),
            )

    def get_session_username(self, token: str) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT username, expires_at FROM sessions WHERE token = ?", (token,)
            ).fetchone()
            if row is None:
                return None
            if datetime.fromisoformat(row["expires_at"]) <= utc_now():
                return None
            return str(row["username"])

    def delete_session(self, token: str) -> None:
        with self.transaction() as cur:
            cur.execute("DELETE FROM sessions WHERE token = ?", (token,))
