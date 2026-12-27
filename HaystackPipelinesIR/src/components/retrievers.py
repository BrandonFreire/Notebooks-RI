"""Custom Haystack retrieval components: LexicalQueryPreprocessor and MultiModelRetriever."""

from __future__ import annotations

import copy
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from haystack import Document, component, default_from_dict, default_to_dict
from haystack.document_stores.in_memory import InMemoryDocumentStore

from src.components.indexer import InvertedIndexArtifact
from src.components.preprocessor import preprocess_tokens

SUPPORTED_MODELS: tuple[str, ...] = ("jaccard", "tfidf", "bm25")


def _validate_model(model: str) -> str:
    if not isinstance(model, str) or model not in SUPPORTED_MODELS:
        raise ValueError(
            f"Unsupported retrieval model {model!r}; expected one of {SUPPORTED_MODELS}."
        )
    return model


def _validate_top_k(top_k: int, name: str = "top_k") -> int:
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError(f"{name} must be a positive integer, got {top_k!r}")
    return top_k


def _validate_k1(k1: float) -> float:
    if isinstance(k1, bool) or not isinstance(k1, (int, float)) or not math.isfinite(k1) or k1 <= 0:
        raise ValueError(f"k1 must be a finite number > 0, got {k1!r}")
    return float(k1)


def _validate_b(b: float) -> float:
    if (
        isinstance(b, bool)
        or not isinstance(b, (int, float))
        or not math.isfinite(b)
        or not (0.0 <= b <= 1.0)
    ):
        raise ValueError(f"b must be a finite number in [0.0, 1.0], got {b!r}")
    return float(b)


def _validate_token_sequence(tokens: Sequence[str], context: str) -> list[str]:
    if isinstance(tokens, (str, bytes, bytearray)) or not isinstance(tokens, Sequence):
        raise TypeError(f"{context} must be a sequence of strings, got {type(tokens).__name__}")
    validated: list[str] = []
    for tok in tokens:
        if not isinstance(tok, str):
            raise TypeError(f"{context} elements must be str, got {type(tok).__name__}")
        validated.append(tok)
    return validated


@component
class LexicalQueryPreprocessor:
    """Haystack component that preprocesses single or batch queries lexically."""

    def __init__(self, stem: bool = False) -> None:
        if not isinstance(stem, bool):
            raise TypeError(f"stem must be bool, got {type(stem).__name__}")
        self.stem = stem

    def to_dict(self) -> dict[str, Any]:
        return default_to_dict(self, stem=self.stem)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LexicalQueryPreprocessor:
        return default_from_dict(cls, data)

    @component.output_types(
        query=str,
        query_tokens=list[str] | None,
        queries_tokens=dict[str, list[str]] | None,
    )
    def run(
        self,
        query: str | None = None,
        queries: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        if (query is None) == (queries is None):
            raise ValueError("Provide exactly one of 'query' or 'queries'.")

        if query is not None:
            if not isinstance(query, str):
                raise TypeError(f"query must be str, got {type(query).__name__}")
            return {
                "query": query,
                "query_tokens": preprocess_tokens(query, stem=self.stem),
                "queries_tokens": None,
            }

        if not isinstance(queries, Mapping):
            raise TypeError(f"queries must be Mapping[str, str], got {type(queries).__name__}")

        queries_tokens: dict[str, list[str]] = {}
        for qid, qtext in queries.items():
            if not isinstance(qid, str):
                raise TypeError(f"Query ID must be str, got {type(qid).__name__}")
            if not qid.strip():
                raise ValueError(f"Query ID must be non-empty, got {qid!r}")
            if not isinstance(qtext, str):
                raise TypeError(
                    f"Query text for {qid!r} must be str, got {type(qtext).__name__}"
                )
            queries_tokens[qid] = preprocess_tokens(qtext, stem=self.stem)

        return {
            "query": "",
            "query_tokens": None,
            "queries_tokens": queries_tokens,
        }


@component
class MultiModelRetriever:
    """Haystack component supporting Jaccard, TF-IDF cosine, and BM25 retrieval."""

    def __init__(
        self,
        index_artifact: InvertedIndexArtifact,
        document_store: InMemoryDocumentStore | None = None,
        model: str = "bm25",
        top_k: int = 10,
        k1: float = 1.5,
        b: float = 0.75,
        stem: bool | None = None,
    ) -> None:
        if not isinstance(index_artifact, InvertedIndexArtifact):
            raise TypeError(
                f"index_artifact must be InvertedIndexArtifact, got {type(index_artifact).__name__}"
            )
        if document_store is not None and not isinstance(document_store, InMemoryDocumentStore):
            raise TypeError(
                f"document_store must be InMemoryDocumentStore or None, got {type(document_store).__name__}"
            )

        self.model = _validate_model(model)
        self.top_k = _validate_top_k(top_k, "top_k")
        self.k1 = _validate_k1(k1)
        self.b = _validate_b(b)

        if stem is not None:
            if not isinstance(stem, bool):
                raise TypeError(f"stem must be bool or None, got {type(stem).__name__}")
            if stem != index_artifact.stem:
                raise ValueError(
                    f"Index stem={index_artifact.stem} does not match requested stem={stem}."
                )

        self.index_artifact = index_artifact
        self.document_store = document_store
        self.stem: bool = index_artifact.stem

        n_docs = index_artifact.N

        # Precompute unique token counts |D| for exact binary Jaccard similarity.
        unique_lengths: dict[str, int] = {doc_id: 0 for doc_id in index_artifact.doc_lengths}
        for doc_tfs in index_artifact.postings.values():
            for doc_id in doc_tfs:
                unique_lengths[doc_id] += 1
        self._doc_unique_lengths: dict[str, int] = unique_lengths

        # Precompute TF-IDF IDF and L2 document norms matching main:src/retrievers.py.
        self._tfidf_idf: dict[str, float] = (
            {term: math.log(n_docs / df) for term, df in index_artifact.df.items()}
            if n_docs > 0
            else {}
        )
        squared_norms: Counter[str] = Counter()
        for term, postings in index_artifact.postings.items():
            idf_val = self._tfidf_idf[term]
            if idf_val == 0.0:
                continue
            for doc_id, tf in postings.items():
                squared_norms[doc_id] += ((1.0 + math.log(tf)) * idf_val) ** 2
        self._doc_norms: dict[str, float] = {
            doc_id: math.sqrt(sq) for doc_id, sq in squared_norms.items()
        }

        # Precompute BM25 average document length, IDF, and length normalization.
        self._avgdl: float = (
            sum(index_artifact.doc_lengths.values()) / n_docs if n_docs > 0 else 0.0
        )
        self._bm25_idf: dict[str, float] = (
            {
                term: math.log1p((n_docs - df + 0.5) / (df + 0.5))
                for term, df in index_artifact.df.items()
            }
            if n_docs > 0
            else {}
        )
        self._length_norm: dict[str, float] = (
            {
                doc_id: self.k1 * (1.0 - self.b + self.b * dl / self._avgdl)
                for doc_id, dl in index_artifact.doc_lengths.items()
            }
            if self._avgdl > 0.0
            else {}
        )

    def to_dict(self) -> dict[str, Any]:
        return default_to_dict(
            self,
            index_artifact=self.index_artifact,
            document_store=self.document_store,
            model=self.model,
            top_k=self.top_k,
            k1=self.k1,
            b=self.b,
            stem=self.stem,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MultiModelRetriever:
        copied = copy.deepcopy(data)
        init_params = copied.get("init_parameters")
        if isinstance(init_params, dict):
            raw_artifact = init_params.get("index_artifact")
            if isinstance(raw_artifact, Mapping):
                init_params["index_artifact"] = InvertedIndexArtifact.from_dict(raw_artifact)
        return default_from_dict(cls, copied)

    def _score_jaccard(self, query_tokens: Sequence[str], k: int) -> list[tuple[str, float]]:
        q_set = set(query_tokens)
        if not q_set or self.index_artifact.N == 0:
            return []

        overlap: Counter[str] = Counter()
        for term in q_set:
            postings = self.index_artifact.postings.get(term)
            if postings:
                for doc_id in postings:
                    overlap[doc_id] += 1

        q_size = len(q_set)
        scored: list[tuple[str, float]] = []
        for doc_id, inter_size in overlap.items():
            union_size = q_size + self._doc_unique_lengths[doc_id] - inter_size
            if union_size <= 0:
                continue
            score = inter_size / union_size
            if score > 0.0:
                scored.append((doc_id, score))

        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[:k]

    def _score_tfidf(self, query_tokens: Sequence[str], k: int) -> list[tuple[str, float]]:
        if self.index_artifact.N == 0:
            return []

        frequencies = Counter(query_tokens)
        query_weights = {
            term: (1.0 + math.log(tf)) * self._tfidf_idf[term]
            for term, tf in frequencies.items()
            if self._tfidf_idf.get(term, 0.0) > 0.0
        }
        query_norm = math.sqrt(sum(w * w for w in query_weights.values()))
        if query_norm == 0.0:
            return []

        dots: Counter[str] = Counter()
        for term, q_weight in query_weights.items():
            idf_val = self._tfidf_idf[term]
            for doc_id, tf in self.index_artifact.postings[term].items():
                dots[doc_id] += q_weight * (1.0 + math.log(tf)) * idf_val

        scored = [
            (doc_id, dot / (query_norm * self._doc_norms[doc_id]))
            for doc_id, dot in dots.items()
            if self._doc_norms.get(doc_id, 0.0) > 0.0
        ]
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[:k]

    def _score_bm25(self, query_tokens: Sequence[str], k: int) -> list[tuple[str, float]]:
        if self._avgdl == 0.0:
            return []

        scores: Counter[str] = Counter()
        for term in sorted(set(query_tokens)):
            postings = self.index_artifact.postings.get(term)
            if postings is None:
                continue
            idf_val = self._bm25_idf[term]
            for doc_id, tf in postings.items():
                scores[doc_id] += (
                    idf_val * tf * (self.k1 + 1.0) / (tf + self._length_norm[doc_id])
                )

        scored = list(scores.items())
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[:k]

    def score_tokens(
        self,
        query_tokens: Sequence[str],
        top_k: int | None = None,
        model: str | None = None,
    ) -> list[tuple[str, float]]:
        """Score preprocessed query tokens against the inverted index."""
        effective_model = self.model if model is None else _validate_model(model)
        effective_k = self.top_k if top_k is None else _validate_top_k(top_k, "top_k")
        validated_tokens = _validate_token_sequence(query_tokens, "query_tokens")

        if effective_model == "jaccard":
            return self._score_jaccard(validated_tokens, effective_k)
        if effective_model == "tfidf":
            return self._score_tfidf(validated_tokens, effective_k)
        return self._score_bm25(validated_tokens, effective_k)

    def _hydrate(self, scored: Sequence[tuple[str, float]]) -> list[Document]:
        storage = self.document_store.storage if self.document_store is not None else None
        docs: list[Document] = []
        for doc_id, score in scored:
            stored = storage.get(doc_id) if storage is not None else None
            if stored is not None:
                docs.append(
                    Document(
                        id=stored.id,
                        content=stored.content,
                        meta=dict(stored.meta) if stored.meta else {},
                        score=float(score),
                    )
                )
            else:
                docs.append(Document(id=doc_id, content="", meta={}, score=float(score)))
        return docs

    def search(
        self,
        query: str,
        k: int | None = None,
        model: str | None = None,
    ) -> list[Document]:
        """Preprocess a raw query string and return ranked Haystack Documents."""
        if not isinstance(query, str):
            raise TypeError(f"query must be str, got {type(query).__name__}")
        tokens = preprocess_tokens(query, stem=self.stem)
        return self._hydrate(self.score_tokens(tokens, top_k=k, model=model))

    @component.output_types(
        documents=list[Document],
        rankings_by_query=dict[str, list[str]] | None,
    )
    def run(
        self,
        query_tokens: list[str] | None = None,
        queries_tokens: dict[str, list[str]] | None = None,
        query: str | None = None,
        model: str | None = None,
        top_k: int | None = None,
    ) -> dict[str, Any]:
        effective_model = self.model if model is None else _validate_model(model)
        effective_k = self.top_k if top_k is None else _validate_top_k(top_k, "top_k")

        provided = sum(
            item is not None for item in (query_tokens, queries_tokens, query)
        )
        if provided != 1:
            raise ValueError(
                "Provide exactly one of 'query_tokens', 'queries_tokens', or 'query'."
            )

        if queries_tokens is not None:
            if not isinstance(queries_tokens, Mapping):
                raise TypeError(
                    f"queries_tokens must be Mapping, got {type(queries_tokens).__name__}"
                )
            rankings_by_query: dict[str, list[str]] = {}
            for qid, q_toks in queries_tokens.items():
                if not isinstance(qid, str) or not qid.strip():
                    raise ValueError(f"Invalid query ID in queries_tokens: {qid!r}")
                scored = self.score_tokens(
                    q_toks,
                    top_k=effective_k,
                    model=effective_model,
                )
                rankings_by_query[qid] = [doc_id for doc_id, _ in scored]
            return {
                "documents": [],
                "rankings_by_query": rankings_by_query,
            }

        if query_tokens is not None:
            scored = self.score_tokens(
                query_tokens,
                top_k=effective_k,
                model=effective_model,
            )
            return {
                "documents": self._hydrate(scored),
                "rankings_by_query": None,
            }

        assert query is not None
        if not isinstance(query, str):
            raise TypeError(f"query must be str, got {type(query).__name__}")
        tokens = preprocess_tokens(query, stem=self.stem)
        scored = self.score_tokens(
            tokens,
            top_k=effective_k,
            model=effective_model,
        )
        return {
            "documents": self._hydrate(scored),
            "rankings_by_query": None,
        }
