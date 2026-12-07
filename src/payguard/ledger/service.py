from __future__ import annotations

from collections import defaultdict
import json
import threading
import uuid

from payguard.domain.exceptions import (
    AccountAlreadyExistsError,
    AccountNotFoundError,
    CurrencyMismatchError,
    IllegalStateTransitionError,
    InsufficientFundsError,
    InvalidAmountError,
)
from payguard.domain.models import (
    VALID_TRANSITIONS,
    Account,
    Currency,
    EntryDirection,
    LedgerEntry,
    PaymentOrder,
    PaymentStatus,
    utc_now,
)
from payguard.storage.sqlite_store import SQLiteStore


def allocate_exact_equal_split(total_cents: int, participants: list[str]) -> dict[str, int]:
    """Split integer minor units evenly across participants without penny drift."""
    if total_cents <= 0:
        raise InvalidAmountError("Total split amount must be positive integer minor units.")
    if not participants:
        raise InvalidAmountError("At least one participant is required.")
    if len(set(participants)) != len(participants):
        raise InvalidAmountError("Participants must be unique.")

    base, remainder = divmod(total_cents, len(participants))
    shares = {
        participant: base + (1 if idx < remainder else 0)
        for idx, participant in enumerate(participants)
    }
    return shares


class PaymentStateMachine:
    """Deterministic validator for payment lifecycle transitions."""

    @staticmethod
    def transition(order: PaymentOrder, next_status: PaymentStatus) -> PaymentOrder:
        if next_status not in VALID_TRANSITIONS[order.status]:
            raise IllegalStateTransitionError(
                f"Illegal transition for {order.tx_id}: {order.status.value} -> {next_status.value}"
            )
        order.status = next_status
        order.updated_at = utc_now()
        return order


class LedgerService:
    """Thread-safe, deadlock-free double-entry ledger backed by SQLite ACID transactions."""

    def __init__(self, store: SQLiteStore) -> None:
        self._store = store
        self._account_locks: dict[str, threading.RLock] = {}
        self._lock_registry_guard = threading.Lock()

    def _get_account_lock(self, account_id: str) -> threading.RLock:
        with self._lock_registry_guard:
            if account_id not in self._account_locks:
                self._account_locks[account_id] = threading.RLock()
            return self._account_locks[account_id]

    @staticmethod
    def clearing_account_id(currency: Currency) -> str:
        return f"__CLEARING_{currency.value}__"

    def _ensure_clearing_account(self, cur, currency: Currency) -> str:
        clearing_id = self.clearing_account_id(currency)
        row = cur.execute(
            "SELECT 1 FROM accounts WHERE account_id = ?", (clearing_id,)
        ).fetchone()
        if row is None:
            cur.execute(
                """
                INSERT INTO accounts (account_id, currency, balance_cents, allow_negative, version, created_at)
                VALUES (?, ?, 0, 1, 1, ?)
                """,
                (clearing_id, currency.value, utc_now().isoformat()),
            )
        return clearing_id

    def create_account(
        self,
        account_id: str,
        currency: Currency,
        initial_cents: int = 0,
        allow_negative: bool = False,
    ) -> Account:
        """Create an account; initial funding posts a balanced pair from clearing."""
        if initial_cents < 0 and not allow_negative:
            raise InvalidAmountError("Initial balance cannot be negative.")
        if not account_id.strip():
            raise InvalidAmountError("account_id cannot be empty.")

        now = utc_now()
        with self._store.transaction() as cur:
            existing = cur.execute(
                "SELECT 1 FROM accounts WHERE account_id = ?", (account_id,)
            ).fetchone()
            if existing is not None:
                raise AccountAlreadyExistsError(f"Account '{account_id}' already exists.")

            cur.execute(
                """
                INSERT INTO accounts (account_id, currency, balance_cents, allow_negative, version, created_at)
                VALUES (?, ?, 0, ?, 1, ?)
                """,
                (account_id, currency.value, int(allow_negative), now.isoformat()),
            )

            if initial_cents > 0:
                clearing_id = self._ensure_clearing_account(cur, currency)
                self._post_double_entry_in_tx(
                    cur=cur,
                    tx_id=f"fund-{account_id}-{uuid.uuid4().hex[:8]}",
                    from_id=clearing_id,
                    to_id=account_id,
                    amount_cents=initial_cents,
                    currency=currency,
                )

        account = self._store.get_account(account_id)
        assert account is not None
        return account

    def get_account(self, account_id: str) -> Account:
        account = self._store.get_account(account_id)
        if account is None:
            raise AccountNotFoundError(f"Account '{account_id}' not found.")
        return account

    def transfer(
        self,
        tx_id: str,
        from_id: str,
        to_id: str,
        amount_cents: int,
        currency: Currency,
        *,
        outbox_event_type: str | None = None,
    ) -> tuple[LedgerEntry, LedgerEntry]:
        """Execute an atomic, idempotent, deadlock-free double-entry transfer."""
        if amount_cents <= 0:
            raise InvalidAmountError("Transfer amount must be positive integer minor units.")
        if from_id == to_id:
            raise InvalidAmountError("Self-transfer is not permitted.")

        # Acquire per-account locks in deterministic canonical order to prevent A->B vs B->A deadlocks.
        first_id, second_id = (from_id, to_id) if from_id < to_id else (to_id, from_id)
        with self._get_account_lock(first_id), self._get_account_lock(second_id):
            existing = self._store.get_ledger_entries_for_tx(tx_id)
            if existing:
                if len(existing) != 2:
                    raise IllegalStateTransitionError(f"Corrupt ledger state for tx '{tx_id}'.")
                debit = next(e for e in existing if e.direction == EntryDirection.DEBIT)
                credit = next(e for e in existing if e.direction == EntryDirection.CREDIT)
                return debit, credit

            with self._store.transaction() as cur:
                # Re-check inside serialized DB transaction to prevent TOCTOU across threads.
                rows = cur.execute(
                    "SELECT * FROM ledger_entries WHERE tx_id = ? ORDER BY direction DESC",
                    (tx_id,),
                ).fetchall()
                if rows:
                    return (
                        self._store._row_to_entry(rows[0]),
                        self._store._row_to_entry(rows[1]),
                    )

                debit_entry, credit_entry = self._post_double_entry_in_tx(
                    cur=cur,
                    tx_id=tx_id,
                    from_id=from_id,
                    to_id=to_id,
                    amount_cents=amount_cents,
                    currency=currency,
                )

                if outbox_event_type is not None:
                    outbox_payload = json.dumps(
                        {
                            "tx_id": tx_id,
                            "amount_cents": amount_cents,
                            "currency": currency.value,
                        }
                    )
                    cur.execute(
                        """
                        INSERT INTO outbox_events (event_id, tx_id, event_type, payload_json, status, created_at)
                        VALUES (?, ?, ?, ?, 'PENDING', ?)
                        """,
                        (
                            str(uuid.uuid4()),
                            tx_id,
                            outbox_event_type,
                            outbox_payload,
                            utc_now().isoformat(),
                        ),
                    )
                return debit_entry, credit_entry

    def _post_double_entry_in_tx(
        self,
        cur,
        tx_id: str,
        from_id: str,
        to_id: str,
        amount_cents: int,
        currency: Currency,
    ) -> tuple[LedgerEntry, LedgerEntry]:
        src_row = cur.execute("SELECT * FROM accounts WHERE account_id = ?", (from_id,)).fetchone()
        dst_row = cur.execute("SELECT * FROM accounts WHERE account_id = ?", (to_id,)).fetchone()

        if src_row is None:
            raise AccountNotFoundError(f"Source account '{from_id}' not found.")
        if dst_row is None:
            raise AccountNotFoundError(f"Destination account '{to_id}' not found.")

        if src_row["currency"] != currency.value or dst_row["currency"] != currency.value:
            raise CurrencyMismatchError("Currency mismatch across transfer accounts.")

        src_balance = int(src_row["balance_cents"])
        if not bool(src_row["allow_negative"]) and src_balance < amount_cents:
            raise InsufficientFundsError(
                f"Account '{from_id}' has {src_balance} {currency.value} minor units, needs {amount_cents}."
            )

        now = utc_now()
        debit_entry = LedgerEntry(
            entry_id=str(uuid.uuid4()),
            tx_id=tx_id,
            account_id=from_id,
            direction=EntryDirection.DEBIT,
            amount_cents=amount_cents,
            currency=currency,
            created_at=now,
        )
        credit_entry = LedgerEntry(
            entry_id=str(uuid.uuid4()),
            tx_id=tx_id,
            account_id=to_id,
            direction=EntryDirection.CREDIT,
            amount_cents=amount_cents,
            currency=currency,
            created_at=now,
        )

        # Optimistic CAS on version ensures no concurrent writer slipped past lock boundaries.
        res_src = cur.execute(
            """
            UPDATE accounts SET balance_cents = balance_cents - ?, version = version + 1
            WHERE account_id = ? AND version = ?
            """,
            (amount_cents, from_id, int(src_row["version"])),
        )
        res_dst = cur.execute(
            """
            UPDATE accounts SET balance_cents = balance_cents + ?, version = version + 1
            WHERE account_id = ? AND version = ?
            """,
            (amount_cents, to_id, int(dst_row["version"])),
        )
        if res_src.rowcount != 1 or res_dst.rowcount != 1:
            raise IllegalStateTransitionError("Concurrent balance version conflict.")

        for entry in (debit_entry, credit_entry):
            cur.execute(
                """
                INSERT INTO ledger_entries (entry_id, tx_id, account_id, direction, amount_cents, currency, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry.entry_id,
                    entry.tx_id,
                    entry.account_id,
                    entry.direction.value,
                    entry.amount_cents,
                    entry.currency.value,
                    entry.created_at.isoformat(),
                ),
            )
        return debit_entry, credit_entry

    def verify_invariants(self) -> dict[str, object]:
        """Audit double-entry conservation across every tx, every account, and every currency."""
        accounts = self._store.list_accounts()
        net_by_currency: dict[str, int] = defaultdict(int)
        account_mismatches: list[str] = []

        for acc in accounts:
            net_by_currency[acc.currency.value] += acc.balance_cents
            entries = self._store.get_ledger_entries_for_account(acc.account_id)
            derived = sum(
                e.amount_cents if e.direction == EntryDirection.CREDIT else -e.amount_cents
                for e in entries
            )
            if derived != acc.balance_cents:
                account_mismatches.append(acc.account_id)

        unbalanced_txs = self._store.get_unbalanced_tx_ids()
        zero_sum_ok = all(total == 0 for total in net_by_currency.values())
        return {
            "balanced": zero_sum_ok and not account_mismatches and not unbalanced_txs,
            "net_by_currency": dict(net_by_currency),
            "account_mismatches": account_mismatches,
            "unbalanced_txs": unbalanced_txs,
        }
