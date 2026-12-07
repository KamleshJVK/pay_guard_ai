from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest

from payguard.domain.exceptions import CurrencyMismatchError, InsufficientFundsError, InvalidAmountError
from payguard.domain.models import Currency
from payguard.ledger.service import LedgerService, allocate_exact_equal_split
from payguard.storage.sqlite_store import SQLiteStore


def test_exact_equal_split_no_penny_drift() -> None:
    shares = allocate_exact_equal_split(1000, ["alice", "bob", "charlie"])
    assert shares == {"alice": 334, "bob": 333, "charlie": 333}
    assert sum(shares.values()) == 1000


def test_concurrent_bidirectional_transfers_deadlock_free_and_balanced() -> None:
    store = SQLiteStore(":memory:")
    ledger = LedgerService(store)
    ledger.create_account("acc_a", Currency.USD, initial_cents=100_000)
    ledger.create_account("acc_b", Currency.USD, initial_cents=100_000)

    def run_transfer(idx: int) -> None:
        src, dst = ("acc_a", "acc_b") if idx % 2 == 0 else ("acc_b", "acc_a")
        ledger.transfer(f"tx_{idx}", src, dst, amount_cents=250, currency=Currency.USD)

    with ThreadPoolExecutor(max_workers=12) as pool:
        list(pool.map(run_transfer, range(60)))

    acc_a = ledger.get_account("acc_a")
    acc_b = ledger.get_account("acc_b")
    assert acc_a.balance_cents + acc_b.balance_cents == 200_000

    audit = ledger.verify_invariants()
    assert audit["balanced"] is True
    assert audit["account_mismatches"] == []
    assert audit["unbalanced_txs"] == []
    store.close()


def test_transfer_validation_guards() -> None:
    store = SQLiteStore(":memory:")
    ledger = LedgerService(store)
    ledger.create_account("u1", Currency.USD, initial_cents=500)
    ledger.create_account("u2", Currency.INR, initial_cents=500)
    ledger.create_account("u3", Currency.USD, initial_cents=0)

    with pytest.raises(InvalidAmountError):
        ledger.transfer("t1", "u1", "u3", 0, Currency.USD)

    with pytest.raises(InvalidAmountError):
        ledger.transfer("t2", "u1", "u1", 100, Currency.USD)

    with pytest.raises(CurrencyMismatchError):
        ledger.transfer("t3", "u1", "u2", 100, Currency.USD)

    with pytest.raises(InsufficientFundsError):
        ledger.transfer("t4", "u1", "u3", 600, Currency.USD)

    store.close()
