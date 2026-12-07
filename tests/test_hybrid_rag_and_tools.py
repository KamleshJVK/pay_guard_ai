from __future__ import annotations

import pytest

from payguard.copilot.hybrid_rag import HybridRetriever
from payguard.copilot.tools import ReadOnlyCopilotTools
from payguard.risk.velocity import VelocityTracker
from payguard.storage.sqlite_store import SQLiteStore


def test_hybrid_rag_retrieves_relevant_policies() -> None:
    retriever = HybridRetriever()
    recon_hits = retriever.search("settlement break webhook reported_amount_cents mismatch", top_k=2)
    assert recon_hits
    assert recon_hits[0].doc_id == "POL-RECON-001"

    sec_hits = retriever.search("prompt injection ignore previous rules", top_k=2)
    assert any(c.doc_id == "POL-SEC-009" for c in sec_hits)


def test_read_only_tools_reject_unknown_or_mutating_calls() -> None:
    store = SQLiteStore(":memory:")
    tools = ReadOnlyCopilotTools(store, VelocityTracker(), HybridRetriever())

    with pytest.raises(ValueError, match="not in the read-only allowlist"):
        tools.execute_by_name("transfer_funds", {"amount_cents": 999999})

    res = tools.execute_by_name("search_policy_docs", {"query": "Visa 10.4", "top_k": 2})
    assert len(res["results"]) == 2
    assert "search_policy_docs" in tools.invoked_tools
    store.close()
