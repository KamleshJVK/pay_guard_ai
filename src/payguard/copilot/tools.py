from __future__ import annotations

from typing import Any, Callable

from payguard.copilot.hybrid_rag import HybridRetriever
from payguard.risk.velocity import VelocityTracker
from payguard.storage.sqlite_store import SQLiteStore


class ReadOnlyCopilotTools:
    """Strictly read-only deterministic tools exposed to the Dispute Copilot."""

    ALLOWED_TOOL_NAMES: frozenset[str] = frozenset(
        {
            "get_transaction_and_ledger_trail",
            "get_account_velocity_features",
            "get_psp_webhooks",
            "search_policy_docs",
        }
    )

    def __init__(
        self,
        store: SQLiteStore,
        tracker: VelocityTracker,
        retriever: HybridRetriever,
    ) -> None:
        self._store = store
        self._tracker = tracker
        self._retriever = retriever
        self.invoked_tools: list[str] = []
        self.observed_evidence_refs: set[str] = set()
        self.observed_policy_ids: set[str] = set()

    def get_transaction_and_ledger_trail(self, tx_id: str) -> dict[str, Any]:
        """Fetch payment order status, risk metadata, and immutable double-entry ledger entries.

        Args:
            tx_id: The payment transaction identifier.
        """
        self.invoked_tools.append("get_transaction_and_ledger_trail")
        order = self._store.get_payment_order(tx_id)
        if order is None:
            return {"found": False, "tx_id": tx_id}

        entries = self._store.get_ledger_entries_for_tx(tx_id)
        self.observed_evidence_refs.add(order.tx_id)
        if order.psp_reference:
            self.observed_evidence_refs.add(order.psp_reference)
        for entry in entries:
            self.observed_evidence_refs.add(entry.entry_id)

        return {
            "found": True,
            "tx_id": order.tx_id,
            "payer_account_id": order.payer_account_id,
            "merchant_account_id": order.merchant_account_id,
            "amount_cents": order.amount_cents,
            "currency": order.currency.value,
            "status": order.status.value,
            "psp_provider": order.psp_provider,
            "psp_reference": order.psp_reference,
            "risk_score": order.risk_score,
            "risk_action": order.risk_action.value,
            "ledger_entries": [
                {
                    "entry_id": e.entry_id,
                    "account_id": e.account_id,
                    "direction": e.direction.value,
                    "amount_cents": e.amount_cents,
                }
                for e in entries
            ],
        }

    def get_account_velocity_features(self, account_id: str) -> dict[str, Any]:
        """Fetch real-time sliding-window velocity and device telemetry for a payer account.

        Args:
            account_id: The payer account identifier.
        """
        self.invoked_tools.append("get_account_velocity_features")
        features = self._tracker.get_latest_features(account_id)
        self.observed_evidence_refs.add(f"velocity:{account_id}")
        return features.model_dump(mode="json")

    def get_psp_webhooks(self, tx_id: str) -> dict[str, Any]:
        """Fetch upstream PSP webhook events received for a payment transaction.

        Args:
            tx_id: The payment transaction identifier.
        """
        self.invoked_tools.append("get_psp_webhooks")
        webhooks = self._store.get_webhooks_for_tx(tx_id)
        for wh in webhooks:
            self.observed_evidence_refs.add(wh.webhook_id)
        return {
            "tx_id": tx_id,
            "webhook_count": len(webhooks),
            "webhooks": [
                {
                    "webhook_id": wh.webhook_id,
                    "provider": wh.provider,
                    "event_type": wh.event_type,
                    "reported_amount_cents": wh.reported_amount_cents,
                    "currency": wh.currency.value,
                }
                for wh in webhooks
            ],
        }

    def search_policy_docs(self, query: str, top_k: int = 3) -> dict[str, Any]:
        """Search payment compliance and chargeback policy documents using hybrid RAG.

        Args:
            query: Search query describing dispute reason code or risk scenario.
            top_k: Maximum number of policy chunks to retrieve.
        """
        self.invoked_tools.append("search_policy_docs")
        bounded_k = max(1, min(top_k, 5))
        chunks = self._retriever.search(query, top_k=bounded_k)
        for chunk in chunks:
            self.observed_policy_ids.add(chunk.doc_id)
        return {
            "query": query,
            "results": [
                {
                    "doc_id": c.doc_id,
                    "title": c.title,
                    "category": c.category,
                    "text": c.text,
                    "rrf_score": c.rrf_score,
                }
                for c in chunks
            ],
        }

    def execute_by_name(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        """Execute an allowlisted read-only tool; rejects unknown or mutating calls."""
        if name not in self.ALLOWED_TOOL_NAMES:
            raise ValueError(f"Tool '{name}' is not in the read-only allowlist.")
        method: Callable[..., dict[str, Any]] = getattr(self, name)
        return method(**args)

    def as_callables(self) -> list[Callable[..., dict[str, Any]]]:
        """Return bound read-only methods for Gemini tool declaration."""
        return [
            self.get_transaction_and_ledger_trail,
            self.get_account_velocity_features,
            self.get_psp_webhooks,
            self.search_policy_docs,
        ]
