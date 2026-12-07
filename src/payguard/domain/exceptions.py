from __future__ import annotations


class PayGuardError(Exception):
    """Base domain error carrying a machine-readable code and HTTP status."""

    code: str = "PAYGUARD_ERROR"
    http_status: int = 400

    def __init__(self, message: str, *, code: str | None = None, http_status: int | None = None) -> None:
        super().__init__(message)
        if code is not None:
            self.code = code
        if http_status is not None:
            self.http_status = http_status


class AccountNotFoundError(PayGuardError):
    code = "ACCOUNT_NOT_FOUND"
    http_status = 404


class AccountAlreadyExistsError(PayGuardError):
    code = "ACCOUNT_ALREADY_EXISTS"
    http_status = 409


class TransactionNotFoundError(PayGuardError):
    code = "TRANSACTION_NOT_FOUND"
    http_status = 404


class InvalidAmountError(PayGuardError):
    code = "INVALID_AMOUNT"
    http_status = 422


class CurrencyMismatchError(PayGuardError):
    code = "CURRENCY_MISMATCH"
    http_status = 422


class InsufficientFundsError(PayGuardError):
    code = "INSUFFICIENT_FUNDS"
    http_status = 409


class IdempotencyConflictError(PayGuardError):
    code = "IDEMPOTENCY_PAYLOAD_MISMATCH"
    http_status = 409


class ConcurrentRequestInFlightError(PayGuardError):
    code = "REQUEST_IN_FLIGHT"
    http_status = 409


class IllegalStateTransitionError(PayGuardError):
    code = "ILLEGAL_STATE_TRANSITION"
    http_status = 409


class PolicyViolationError(PayGuardError):
    code = "POLICY_VIOLATION"
    http_status = 403


class GuardrailViolationError(PayGuardError):
    code = "GUARDRAIL_VIOLATION"
    http_status = 422
