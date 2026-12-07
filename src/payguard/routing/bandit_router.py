from __future__ import annotations

from dataclasses import dataclass
import random
import threading
import time
from typing import Callable

from payguard.domain.models import Currency, PSPOutcome
from payguard.routing.circuit_breaker import CircuitBreaker, CircuitState
from payguard.routing.psp_simulator import PSPProvider


@dataclass
class _BanditArm:
    alpha: float = 2.0  # Optimistic Beta prior
    beta: float = 1.0
    attempts: int = 0
    successes: int = 0


class ThompsonBanditRouter:
    """Contextual Thompson Sampling router wrapped in deterministic circuit breakers."""

    def __init__(
        self,
        providers: list[PSPProvider],
        exploration_rate: float = 0.05,
        failure_threshold: int = 3,
        cooldown_sec: float = 30.0,
        seed: int = 42,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not providers:
            raise ValueError("At least one PSP provider is required.")
        self._providers: dict[str, PSPProvider] = {p.name: p for p in providers}
        self._breakers: dict[str, CircuitBreaker] = {
            p.name: CircuitBreaker(
                failure_threshold=failure_threshold,
                cooldown_sec=cooldown_sec,
                clock=clock,
            )
            for p in providers
        }
        self._arms: dict[tuple[str, Currency], _BanditArm] = {}
        self._exploration_rate = exploration_rate
        self._rng = random.Random(seed)
        self._lock = threading.Lock()

    def _get_arm(self, provider_name: str, currency: Currency) -> _BanditArm:
        key = (provider_name, currency)
        if key not in self._arms:
            self._arms[key] = _BanditArm()
        return self._arms[key]

    def rank_candidates(self, currency: Currency) -> list[PSPProvider]:
        """Rank healthy, currency-compatible PSPs via Thompson Sampling + fee penalty."""
        with self._lock:
            eligible: list[PSPProvider] = []
            for name, provider in self._providers.items():
                if currency not in provider.supported_currencies:
                    continue
                if self._breakers[name].can_attempt():
                    eligible.append(provider)

            if not eligible:
                return []

            if self._rng.random() < self._exploration_rate and len(eligible) > 1:
                shuffled = list(eligible)
                self._rng.shuffle(shuffled)
                return shuffled

            scored: list[tuple[float, PSPProvider]] = []
            for provider in eligible:
                arm = self._get_arm(provider.name, currency)
                sampled_auth = self._rng.betavariate(arm.alpha, arm.beta)
                # Penalize higher fee rails lightly (~0.01 per 100 bps) so cheaper healthy rails win ties.
                utility = sampled_auth - (provider.fee_bps / 10_000.0) * 0.5
                scored.append((utility, provider))

            scored.sort(key=lambda item: item[0], reverse=True)
            return [provider for _, provider in scored]

    def route_and_charge(
        self, tx_id: str, amount_cents: int, currency: Currency
    ) -> tuple[PSPOutcome, list[str]]:
        """Execute charge with automatic failover across healthy bandit-ranked PSPs."""
        candidates = self.rank_candidates(currency)
        if not candidates:
            return (
                PSPOutcome(
                    provider="NONE",
                    approved=False,
                    psp_reference="no-healthy-psp",
                    latency_ms=0.0,
                    error_code="ALL_CIRCUITS_OPEN",
                ),
                [],
            )

        attempted: list[str] = []
        last_outcome: PSPOutcome | None = None

        for provider in candidates:
            if not self._breakers[provider.name].allow_call():
                continue
            attempted.append(provider.name)
            outcome = provider.charge(tx_id=tx_id, amount_cents=amount_cents, currency=currency)
            last_outcome = outcome

            with self._lock:
                arm = self._get_arm(provider.name, currency)
                arm.attempts += 1
                if outcome.approved:
                    arm.successes += 1
                    arm.alpha += 1.0
                    self._breakers[provider.name].record_success()
                    return outcome, attempted

                arm.beta += 1.0
                # Trip circuit breaker on infrastructure outages/timeouts (not normal user card declines).
                if outcome.timed_out or outcome.error_code in {"PSP_503_UNAVAILABLE", "UPSTREAM_TIMEOUT"}:
                    self._breakers[provider.name].record_failure()
                    continue  # Fail over to next healthy PSP!

                # For non-outage issuer decline, breaker stays closed; stop failover to avoid double-attempt risk.
                self._breakers[provider.name].record_success()
                return outcome, attempted

        assert last_outcome is not None
        return last_outcome, attempted

    def get_stats(self) -> dict[str, dict[str, object]]:
        """Expose current arm posteriors and circuit breaker states for observability."""
        with self._lock:
            stats: dict[str, dict[str, object]] = {}
            for name, provider in self._providers.items():
                breaker_state: CircuitState = self._breakers[name].state
                arms_summary = {
                    cur.value: {
                        "alpha": arm.alpha,
                        "beta": arm.beta,
                        "attempts": arm.attempts,
                        "successes": arm.successes,
                    }
                    for (pname, cur), arm in self._arms.items()
                    if pname == name
                }
                stats[name] = {
                    "fee_bps": provider.fee_bps,
                    "circuit_state": breaker_state.value,
                    "arms": arms_summary,
                }
            return stats
