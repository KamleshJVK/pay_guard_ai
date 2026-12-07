from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import threading
import time
from typing import Callable

from payguard.domain.models import VelocityFeatures

HIGH_RISK_GEOS: frozenset[str] = frozenset({"XX", "NK", "ANON_PROXY"})


@dataclass(frozen=True)
class _VelocityEvent:
    ts: float
    amount_cents: int
    card_fingerprint: str
    device_id: str
    geo_country: str


@dataclass
class _RunningStats:
    """Welford online mean/variance estimator for per-account amount anomaly z-scores."""

    count: int = 0
    mean: float = 0.0
    m2: float = 0.0

    def update(self, value: float) -> None:
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        delta2 = value - self.mean
        self.m2 += delta * delta2

    def zscore(self, value: float) -> float:
        if self.count < 3:
            # Avoid noisy z-scores when an account has minimal transaction history.
            return max(0.0, (value - 20_000.0) / 50_000.0) if value > 20_000 else 0.0
        variance = self.m2 / (self.count - 1)
        std = max(math.sqrt(variance), 1_000.0)
        return round((value - self.mean) / std, 3)


class VelocityTracker:
    """Sliding-window streaming feature store with injectable monotonic clock."""

    FIVE_MIN_SEC = 300.0
    ONE_HOUR_SEC = 3600.0

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._events: dict[str, deque[_VelocityEvent]] = {}
        self._known_devices: dict[str, set[str]] = {}
        self._stats: dict[str, _RunningStats] = {}
        self._lock = threading.Lock()

    def _evict_expired(self, queue: deque[_VelocityEvent], now: float) -> None:
        cutoff_1h = now - self.ONE_HOUR_SEC
        while queue and queue[0].ts <= cutoff_1h:
            queue.popleft()

    def compute_features(
        self,
        account_id: str,
        amount_cents: int,
        card_fingerprint: str,
        device_id: str,
        geo_country: str = "US",
    ) -> VelocityFeatures:
        """Compute point-in-time sliding-window features without mutating state."""
        now = self._clock()
        cutoff_5m = now - self.FIVE_MIN_SEC

        with self._lock:
            queue = self._events.setdefault(account_id, deque())
            self._evict_expired(queue, now)

            tx_count_5m = sum(1 for ev in queue if ev.ts > cutoff_5m)
            tx_count_1h = len(queue)
            total_spend_1h_cents = sum(ev.amount_cents for ev in queue)
            distinct_cards = {ev.card_fingerprint for ev in queue}
            distinct_devices = {ev.device_id for ev in queue}

            known_devs = self._known_devices.get(account_id, set())
            new_device_flag = bool(known_devs) and device_id not in known_devs
            stats = self._stats.get(account_id, _RunningStats())
            amount_zscore = stats.zscore(float(amount_cents))

        return VelocityFeatures(
            account_id=account_id,
            tx_count_5m=tx_count_5m,
            tx_count_1h=tx_count_1h,
            total_spend_1h_cents=total_spend_1h_cents,
            distinct_cards_1h=len(distinct_cards | {card_fingerprint}),
            distinct_devices_1h=len(distinct_devices | {device_id}),
            amount_zscore=amount_zscore,
            new_device_flag=new_device_flag,
            high_risk_geo_flag=geo_country.upper() in HIGH_RISK_GEOS,
        )

    def record_event(
        self,
        account_id: str,
        amount_cents: int,
        card_fingerprint: str,
        device_id: str,
        geo_country: str = "US",
    ) -> None:
        """Append an accepted/attempted transaction into the sliding feature window."""
        now = self._clock()
        with self._lock:
            queue = self._events.setdefault(account_id, deque())
            self._evict_expired(queue, now)
            queue.append(
                _VelocityEvent(
                    ts=now,
                    amount_cents=amount_cents,
                    card_fingerprint=card_fingerprint,
                    device_id=device_id,
                    geo_country=geo_country.upper(),
                )
            )
            self._known_devices.setdefault(account_id, set()).add(device_id)
            self._stats.setdefault(account_id, _RunningStats()).update(float(amount_cents))

    def get_latest_features(self, account_id: str) -> VelocityFeatures:
        """Return current sliding-window telemetry for read-only investigation tools."""
        now = self._clock()
        cutoff_5m = now - self.FIVE_MIN_SEC
        with self._lock:
            queue = self._events.setdefault(account_id, deque())
            self._evict_expired(queue, now)
            tx_count_5m = sum(1 for ev in queue if ev.ts > cutoff_5m)
            tx_count_1h = len(queue)
            total_spend = sum(ev.amount_cents for ev in queue)
            distinct_cards = len({ev.card_fingerprint for ev in queue})
            distinct_devices = len({ev.device_id for ev in queue})
            high_risk_geo = any(ev.geo_country in HIGH_RISK_GEOS for ev in queue)
        return VelocityFeatures(
            account_id=account_id,
            tx_count_5m=tx_count_5m,
            tx_count_1h=tx_count_1h,
            total_spend_1h_cents=total_spend,
            distinct_cards_1h=distinct_cards,
            distinct_devices_1h=distinct_devices,
            amount_zscore=0.0,
            new_device_flag=False,
            high_risk_geo_flag=high_risk_geo,
        )
