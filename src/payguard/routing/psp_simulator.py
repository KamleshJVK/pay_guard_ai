from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import random
import uuid

from payguard.domain.models import Currency, PSPOutcome


class PSPProvider(ABC):
    """Abstract payment service provider interface."""

    name: str
    fee_bps: int
    supported_currencies: frozenset[Currency]

    @abstractmethod
    def charge(self, tx_id: str, amount_cents: int, currency: Currency) -> PSPOutcome:
        """Attempt payment authorization & capture with the upstream rail."""


@dataclass
class SimulatedPSP(PSPProvider):
    """Configurable PSP simulator modeling approval rates, timeouts, and amount drift."""

    name: str
    fee_bps: int
    base_auth_rate: float
    base_latency_ms: float
    supported_currencies: frozenset[Currency] = frozenset(Currency)
    failure_mode: str = "healthy"  # healthy | outage | timeout | mismatch
    seed: int = 42

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)

    def charge(self, tx_id: str, amount_cents: int, currency: Currency) -> PSPOutcome:
        if currency not in self.supported_currencies:
            return PSPOutcome(
                provider=self.name,
                approved=False,
                psp_reference=f"err-{uuid.uuid4().hex[:10]}",
                latency_ms=5.0,
                error_code="UNSUPPORTED_CURRENCY",
            )

        if self.failure_mode == "timeout":
            return PSPOutcome(
                provider=self.name,
                approved=False,
                psp_reference=f"timeout-{tx_id[:8]}",
                latency_ms=2500.0,
                error_code="UPSTREAM_TIMEOUT",
                timed_out=True,
            )

        if self.failure_mode == "outage":
            return PSPOutcome(
                provider=self.name,
                approved=False,
                psp_reference=f"down-{uuid.uuid4().hex[:10]}",
                latency_ms=25.0,
                error_code="PSP_503_UNAVAILABLE",
            )

        approved = self._rng.random() <= self.base_auth_rate
        settled_cents = amount_cents
        if approved and self.failure_mode == "mismatch":
            # Simulates subtle upstream fee-deduction / rounding bug caught by reconciliation!
            settled_cents = max(1, amount_cents - 100)

        return PSPOutcome(
            provider=self.name,
            approved=approved,
            psp_reference=f"{self.name.lower()}_{uuid.uuid4().hex[:12]}",
            latency_ms=self.base_latency_ms,
            error_code=None if approved else "ISSUER_SOFT_DECLINE",
            settled_amount_cents=settled_cents if approved else 0,
        )


def build_default_psps() -> list[SimulatedPSP]:
    """Create a realistic multi-rail PSP mix with distinct approval and cost profiles."""
    return [
        SimulatedPSP(
            name="StripeSim",
            fee_bps=290,
            base_auth_rate=0.96,
            base_latency_ms=110.0,
            seed=101,
        ),
        SimulatedPSP(
            name="AdyenSim",
            fee_bps=240,
            base_auth_rate=0.94,
            base_latency_ms=130.0,
            seed=202,
        ),
        SimulatedPSP(
            name="LocalRailSim",
            fee_bps=120,
            base_auth_rate=0.82,
            base_latency_ms=90.0,
            seed=303,
        ),
    ]
