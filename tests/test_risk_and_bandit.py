from __future__ import annotations

from payguard.config import Settings
from payguard.domain.models import Currency, RiskAction
from payguard.risk.engine import RiskEngine
from payguard.risk.velocity import VelocityTracker
from payguard.routing.bandit_router import ThompsonBanditRouter
from payguard.routing.circuit_breaker import CircuitBreaker, CircuitState
from payguard.routing.psp_simulator import SimulatedPSP


class FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_velocity_sliding_window_boundaries() -> None:
    clock = FakeClock(1000.0)
    tracker = VelocityTracker(clock=clock)
    engine = RiskEngine(tracker=tracker, settings=Settings())

    # 5 rapid transactions within 5 minutes trigger high velocity / block
    for i in range(6):
        res = engine.assess("acc_vel", 1500, f"card_{i}", "dev_1", "US")

    assert res.action == RiskAction.BLOCK
    assert res.deterministic_override == "HARD_VELOCITY_BREACH"

    # Advance strictly 300s: 5m window clears while 1h still holds events
    clock.advance(300.0)
    f_after_5m = tracker.compute_features("acc_vel", 1500, "card_0", "dev_1", "US")
    assert f_after_5m.tx_count_5m == 0
    assert f_after_5m.tx_count_1h == 6

    # Advance another 3300s (total 3600s): 1h window evicts expired records cleanly
    clock.advance(3300.0)
    f_after_1h = tracker.compute_features("acc_vel", 1500, "card_0", "dev_1", "US")
    assert f_after_1h.tx_count_1h == 0


def test_circuit_breaker_single_probe_half_open_recovery() -> None:
    clock = FakeClock(50.0)
    cb = CircuitBreaker(failure_threshold=2, cooldown_sec=10.0, clock=clock)

    assert cb.allow_call() is True
    cb.record_failure()
    assert cb.state == CircuitState.CLOSED
    cb.record_failure()
    assert cb.state == CircuitState.OPEN
    assert cb.allow_call() is False

    clock.advance(10.0)
    assert cb.can_attempt() is True
    # Only one concurrent HALF_OPEN probe allowed
    assert cb.allow_call() is True
    assert cb.state == CircuitState.HALF_OPEN
    assert cb.allow_call() is False

    cb.record_success()
    assert cb.state == CircuitState.CLOSED
    assert cb.allow_call() is True


def test_bandit_router_fails_over_on_outage_without_leaking_probes() -> None:
    clock = FakeClock(100.0)
    broken_psp = SimulatedPSP(
        name="BrokenPSP",
        fee_bps=50,
        base_auth_rate=1.0,
        base_latency_ms=10.0,
        failure_mode="outage",
    )
    healthy_psp = SimulatedPSP(
        name="HealthyPSP",
        fee_bps=4000,  # Higher fee ensures BrokenPSP is tried first until circuit opens
        base_auth_rate=1.0,
        base_latency_ms=50.0,
        failure_mode="healthy",
    )
    router = ThompsonBanditRouter(
        providers=[broken_psp, healthy_psp],
        exploration_rate=0.0,
        failure_threshold=2,
        cooldown_sec=30.0,
        seed=7,
        clock=clock,
    )

    attempted_history: list[list[str]] = []
    for idx in range(5):
        outcome, attempted = router.route_and_charge(f"tx_{idx}", 5000, Currency.USD)
        assert outcome.approved is True
        assert outcome.provider == "HealthyPSP"
        assert "HealthyPSP" in attempted
        attempted_history.append(attempted)

    stats = router.get_stats()
    assert stats["BrokenPSP"]["circuit_state"] == "OPEN"
    assert stats["HealthyPSP"]["circuit_state"] == "CLOSED"

    # Once BrokenPSP circuit is OPEN, the very next request bypasses BrokenPSP completely.
    outcome_after, attempted_after = router.route_and_charge("tx_after_open", 5000, Currency.USD)
    assert outcome_after.approved is True
    assert outcome_after.provider == "HealthyPSP"
    assert attempted_after == ["HealthyPSP"]
