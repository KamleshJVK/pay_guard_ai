from __future__ import annotations

import math
import time

from payguard.config import Settings
from payguard.domain.models import RiskAction, RiskAssessment, VelocityFeatures
from payguard.risk.velocity import VelocityTracker


class RiskEngine:
    """Sub-50ms online risk scorer pairing deterministic rules with logistic scoring."""

    def __init__(
        self,
        tracker: VelocityTracker,
        settings: Settings | None = None,
        denylisted_accounts: set[str] | None = None,
        denylisted_devices: set[str] | None = None,
    ) -> None:
        self._tracker = tracker
        self._settings = settings or Settings()
        self._denylisted_accounts = denylisted_accounts or set()
        self._denylisted_devices = denylisted_devices or set()

    @staticmethod
    def _sigmoid(x: float) -> float:
        clamped = max(-20.0, min(20.0, x))
        return 1.0 / (1.0 + math.exp(-clamped))

    def _score_features(self, f: VelocityFeatures, amount_cents: int) -> tuple[float, list[str]]:
        """Compute interpretable logistic risk probability in [0.0, 1.0] plus reason codes."""
        reasons: list[str] = []
        logit = -2.4  # Low baseline prior (~8.3% raw probability for normal traffic)

        if f.tx_count_5m >= 3:
            logit += 0.55 * (f.tx_count_5m - 2)
            reasons.append(f"HIGH_5M_VELOCITY:{f.tx_count_5m}")

        if f.distinct_cards_1h >= 2:
            logit += 0.9 * (f.distinct_cards_1h - 1)
            reasons.append(f"MULTI_CARD_1H:{f.distinct_cards_1h}")

        if f.distinct_devices_1h >= 3:
            logit += 0.75 * (f.distinct_devices_1h - 2)
            reasons.append(f"MULTI_DEVICE_1H:{f.distinct_devices_1h}")

        if f.amount_zscore > 2.0:
            logit += min(2.0, 0.45 * (f.amount_zscore - 1.5))
            reasons.append(f"AMOUNT_ANOMALY_Z:{f.amount_zscore}")

        if f.new_device_flag:
            logit += 0.85
            reasons.append("NEW_UNSEEN_DEVICE")

        if f.high_risk_geo_flag:
            logit += 1.75
            reasons.append("HIGH_RISK_GEO")

        if amount_cents >= self._settings.max_auto_allow_cents:
            logit += 1.15
            reasons.append("HIGH_VALUE_THRESHOLD")

        return round(self._sigmoid(logit), 4), reasons

    def assess(
        self,
        account_id: str,
        amount_cents: int,
        card_fingerprint: str,
        device_id: str,
        geo_country: str = "US",
        *,
        record: bool = True,
    ) -> RiskAssessment:
        """Evaluate transaction risk and apply deterministic policy overrides."""
        start = time.perf_counter()
        features = self._tracker.compute_features(
            account_id=account_id,
            amount_cents=amount_cents,
            card_fingerprint=card_fingerprint,
            device_id=device_id,
            geo_country=geo_country,
        )
        score, reasons = self._score_features(features, amount_cents)
        override: str | None = None

        # Deterministic firewall rules take precedence over probabilistic model scores.
        if account_id in self._denylisted_accounts or device_id in self._denylisted_devices:
            action = RiskAction.BLOCK
            score = 1.0
            override = "DENYLIST_MATCH"
            reasons.append(override)
        elif features.tx_count_5m >= 6 or features.distinct_cards_1h >= 4:
            action = RiskAction.BLOCK
            score = max(score, 0.95)
            override = "HARD_VELOCITY_BREACH"
            reasons.append(override)
        elif score >= self._settings.risk_block_threshold:
            action = RiskAction.BLOCK
        elif score >= self._settings.risk_hold_threshold:
            action = RiskAction.HOLD_REVIEW
        elif score >= self._settings.risk_step_up_threshold or amount_cents >= self._settings.max_auto_allow_cents:
            action = RiskAction.STEP_UP_3DS
            if amount_cents >= self._settings.max_auto_allow_cents and score < self._settings.risk_step_up_threshold:
                override = "HIGH_VALUE_STEP_UP"
        else:
            action = RiskAction.ALLOW

        if record:
            self._tracker.record_event(
                account_id=account_id,
                amount_cents=amount_cents,
                card_fingerprint=card_fingerprint,
                device_id=device_id,
                geo_country=geo_country,
            )

        latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
        return RiskAssessment(
            score=score,
            action=action,
            reasons=reasons or ["NORMAL_TRAFFIC"],
            deterministic_override=override,
            features=features,
            latency_ms=latency_ms,
        )
