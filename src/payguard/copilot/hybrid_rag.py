from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import math
import re
from typing import Callable

from payguard.copilot.knowledge_base import DEFAULT_POLICY_DOCS, PolicyDoc

_SUBTOKEN_RE = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class RetrievedChunk:
    doc_id: str
    title: str
    category: str
    text: str
    rrf_score: float
    bm25_rank: int
    dense_rank: int


def _tokenize(text: str) -> list[str]:
    # Split on punctuation/underscores/hyphens so VISA_10_4, Visa 10.4, and POL-VISA-10-4 align.
    return _SUBTOKEN_RE.findall(text.lower())


def _hash_embed(text: str, dims: int = 128) -> list[float]:
    """Deterministic local dense embedding combining unigrams and character trigrams."""
    vec = [0.0] * dims
    tokens = _tokenize(text)
    features = list(tokens)
    for tok in tokens:
        if len(tok) >= 3:
            features.extend(tok[i : i + 3] for i in range(len(tok) - 2))

    for feat in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % dims
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[idx] += sign

    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        return vec
    return [v / norm for v in vec]


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class HybridRetriever:
    """Hybrid BM25 + dense vector retriever fused via Reciprocal Rank Fusion (RRF)."""

    def __init__(
        self,
        docs: list[PolicyDoc] | None = None,
        embed_fn: Callable[[list[str]], list[list[float]] | None] | None = None,
        rrf_k: int = 60,
    ) -> None:
        self._docs = docs if docs is not None else list(DEFAULT_POLICY_DOCS)
        self._rrf_k = rrf_k
        self._embed_fn = embed_fn

        self._doc_tokens: list[list[str]] = [
            _tokenize(f"{d.doc_id} {d.title} {d.category} {d.text}") for d in self._docs
        ]
        self._doc_tf: list[Counter[str]] = [Counter(tokens) for tokens in self._doc_tokens]
        self._avg_dl = (
            sum(len(t) for t in self._doc_tokens) / len(self._doc_tokens)
            if self._doc_tokens
            else 1.0
        )
        self._idf = self._compute_idf()
        self._doc_vectors = self._build_doc_vectors()

    def _compute_idf(self) -> dict[str, float]:
        n_docs = len(self._docs)
        df: Counter[str] = Counter()
        for tf in self._doc_tf:
            df.update(tf.keys())
        return {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def _build_doc_vectors(self) -> list[list[float]]:
        corpus = [f"{d.doc_id} {d.title}: {d.text}" for d in self._docs]
        if self._embed_fn is not None:
            remote = self._embed_fn(corpus)
            if remote and len(remote) == len(corpus):
                return remote
        return [_hash_embed(text) for text in corpus]

    def _bm25_scores(self, query_tokens: list[str], k1: float = 1.5, b: float = 0.75) -> list[float]:
        scores: list[float] = []
        for idx, tf in enumerate(self._doc_tf):
            dl = len(self._doc_tokens[idx])
            score = 0.0
            for term in query_tokens:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                denom = freq + k1 * (1.0 - b + b * (dl / max(self._avg_dl, 1.0)))
                score += idf * (freq * (k1 + 1.0)) / denom
            scores.append(score)
        return scores

    def _embed_query(self, query: str) -> list[float]:
        if self._embed_fn is not None:
            remote = self._embed_fn([query])
            if remote and len(remote) == 1:
                return remote[0]
        return _hash_embed(query)

    def search(self, query: str, top_k: int = 3) -> list[RetrievedChunk]:
        """Retrieve top_k policy documents using BM25 + dense cosine fused via RRF."""
        if not self._docs or top_k <= 0:
            return []

        q_tokens = _tokenize(query)
        bm25 = self._bm25_scores(q_tokens)
        q_vec = self._embed_query(query)
        dense = [_cosine_similarity(q_vec, doc_vec) for doc_vec in self._doc_vectors]

        bm25_order = sorted(range(len(self._docs)), key=lambda i: bm25[i], reverse=True)
        dense_order = sorted(range(len(self._docs)), key=lambda i: dense[i], reverse=True)

        bm25_rank = {doc_idx: rank + 1 for rank, doc_idx in enumerate(bm25_order)}
        dense_rank = {doc_idx: rank + 1 for rank, doc_idx in enumerate(dense_order)}

        fused: list[RetrievedChunk] = []
        for idx, doc in enumerate(self._docs):
            r_bm25 = bm25_rank[idx]
            r_dense = dense_rank[idx]
            rrf = (1.0 / (self._rrf_k + r_bm25)) + (1.0 / (self._rrf_k + r_dense))
            fused.append(
                RetrievedChunk(
                    doc_id=doc.doc_id,
                    title=doc.title,
                    category=doc.category,
                    text=doc.text,
                    rrf_score=round(rrf, 6),
                    bm25_rank=r_bm25,
                    dense_rank=r_dense,
                )
            )

        fused.sort(key=lambda c: c.rrf_score, reverse=True)
        return fused[:top_k]
