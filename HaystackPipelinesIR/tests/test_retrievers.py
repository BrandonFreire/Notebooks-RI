"""Unit and integration tests for retrieval components and Pipeline 3."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from haystack import Document, Pipeline
from haystack.document_stores.in_memory import InMemoryDocumentStore

from src.components import (
    SUPPORTED_MODELS,
    InvertedIndexArtifact,
    InvertedIndexBuilder,
    LexicalQueryPreprocessor,
    MultiModelRetriever,
)
from src.pipelines import (
    build_retrieval_pipeline,
    run_indexing_pipeline,
    run_retrieval_pipeline,
)


def _build_synthetic_store_and_index(
    docs_spec: list[tuple[str, str]],
    *,
    stem: bool = False,
) -> tuple[InMemoryDocumentStore, InvertedIndexArtifact]:
    docs = [Document(id=doc_id, content=text) for doc_id, text in docs_spec]
    return run_indexing_pipeline(docs, stem=stem)


def test_lexical_query_preprocessor_validation_and_roundtrip() -> None:
    with pytest.raises(TypeError):
        LexicalQueryPreprocessor(stem="yes")  # type: ignore[arg-type]

    qp = LexicalQueryPreprocessor(stem=True)
    reloaded = LexicalQueryPreprocessor.from_dict(qp.to_dict())
    assert reloaded.stem is True

    single = reloaded.run(query="Statin drugs don't cause cancers")
    assert single["query"] == "Statin drugs don't cause cancers"
    assert single["query_tokens"] == ["statin", "drug", "caus", "cancer"]
    assert single["queries_tokens"] is None

    batch = reloaded.run(queries={"q1": "Vitamin B12", "q2": "the and of"})
    assert batch["query"] == ""
    assert batch["query_tokens"] is None
    assert batch["queries_tokens"] == {"q1": ["vitamin", "b12"], "q2": []}

    with pytest.raises(ValueError):
        qp.run()
    with pytest.raises(ValueError):
        qp.run(query="a", queries={"q1": "a"})
    with pytest.raises(TypeError):
        qp.run(query=123)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        qp.run(queries=["a"])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        qp.run(queries={"  ": "a"})
    with pytest.raises(TypeError):
        qp.run(queries={"q1": 123})  # type: ignore[dict-item]


def test_multi_model_retriever_validation_errors() -> None:
    store, artifact = _build_synthetic_store_and_index(
        [("d1", "alpha beta"), ("d2", "gamma")],
        stem=False,
    )

    with pytest.raises(TypeError):
        MultiModelRetriever(index_artifact="bad")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        MultiModelRetriever(index_artifact=artifact, document_store="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        MultiModelRetriever(index_artifact=artifact, model="unknown")
    with pytest.raises(ValueError):
        MultiModelRetriever(index_artifact=artifact, top_k=0)
    with pytest.raises(ValueError):
        MultiModelRetriever(index_artifact=artifact, top_k=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        MultiModelRetriever(index_artifact=artifact, k1=0.0)
    with pytest.raises(ValueError):
        MultiModelRetriever(index_artifact=artifact, k1=-1.0)
    with pytest.raises(ValueError):
        MultiModelRetriever(index_artifact=artifact, k1=float("nan"))
    with pytest.raises(ValueError):
        MultiModelRetriever(index_artifact=artifact, k1=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        MultiModelRetriever(index_artifact=artifact, b=-0.01)
    with pytest.raises(ValueError):
        MultiModelRetriever(index_artifact=artifact, b=1.01)
    with pytest.raises(ValueError):
        MultiModelRetriever(index_artifact=artifact, b=float("inf"))
    with pytest.raises(ValueError):
        MultiModelRetriever(index_artifact=artifact, b=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        MultiModelRetriever(index_artifact=artifact, stem="false")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        MultiModelRetriever(index_artifact=artifact, stem=True)

    retriever = MultiModelRetriever(index_artifact=artifact, document_store=store)
    with pytest.raises(ValueError):
        retriever.run()
    with pytest.raises(ValueError):
        retriever.run(query="alpha", query_tokens=["alpha"])
    with pytest.raises(ValueError):
        retriever.run(query="alpha", model="bad")
    with pytest.raises(ValueError):
        retriever.run(query="alpha", top_k=0)
    with pytest.raises(TypeError):
        retriever.score_tokens("alpha")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        retriever.score_tokens([123])  # type: ignore[list-item]


def test_jaccard_exact_unique_token_math_and_tiebreak() -> None:
    # d1 has repeated "alpha" -> unique set {"alpha", "beta"} (|D|=2, NOT doc_lengths=4)
    # d2 and d3 tie on score -> "d2" must sort before "d3"
    # d4 has zero overlap -> excluded
    store, artifact = _build_synthetic_store_and_index(
        [
            ("d1", "alpha alpha alpha beta"),
            ("d3", "alpha gamma"),
            ("d2", "alpha delta"),
            ("d4", "omega"),
        ],
        stem=False,
    )
    assert artifact.doc_lengths["d1"] == 4

    retriever = MultiModelRetriever(
        index_artifact=artifact, document_store=store, model="jaccard", top_k=10
    )
    # Query "alpha alpha beta" -> unique Q = {"alpha", "beta"}, |Q| = 2
    # d1: |Q & D|=2, |Q U D|=2 -> 1.0
    # d2: |Q & D|=1, |Q U D|=3 -> 1/3
    # d3: |Q & D|=1, |Q U D|=3 -> 1/3
    docs = retriever.search("alpha alpha beta")
    assert [d.id for d in docs] == ["d1", "d2", "d3"]
    assert docs[0].score == pytest.approx(1.0, abs=1e-12)
    assert docs[1].score == pytest.approx(1.0 / 3.0, abs=1e-12)
    assert docs[2].score == pytest.approx(1.0 / 3.0, abs=1e-12)
    assert all(0.0 < d.score <= 1.0 for d in docs)

    assert retriever.search("the and of") == []
    assert retriever.search("unseen_token") == []


def test_tfidf_exact_cosine_math_and_zero_idf_guard() -> None:
    store, artifact = _build_synthetic_store_and_index(
        [
            ("d1", "common alpha alpha"),
            ("d2", "common beta"),
            ("d3", "common gamma"),
        ],
        stem=False,
    )
    retriever = MultiModelRetriever(
        index_artifact=artifact, document_store=store, model="tfidf", top_k=10
    )

    # "common" appears in all 3 docs -> idf=ln(3/3)=0 -> skipped!
    assert retriever.search("common") == []

    # Query "common alpha" -> only "alpha" contributes (idf = ln(3/1))
    # Only d1 contains "alpha", and its only non-zero-idf term is "alpha" -> cosine == 1.0
    docs = retriever.search("common alpha")
    assert [d.id for d in docs] == ["d1"]
    assert docs[0].score == pytest.approx(1.0, abs=1e-12)

    # Multi-term hand computation: query "alpha beta"
    # q_w(alpha) = ln(3), q_w(beta) = ln(3), q_norm = sqrt(2) * ln(3)
    # d1 has only alpha (norm = (1 + ln(2))*ln(3)), dot = ln(3)*(1+ln(2))*ln(3)
    # cos(q, d1) = 1 / sqrt(2), cos(q, d2) = 1 / sqrt(2) -> tie-break d1 before d2
    docs_ab = retriever.search("alpha beta")
    assert [d.id for d in docs_ab] == ["d1", "d2"]
    assert docs_ab[0].score == pytest.approx(1.0 / math.sqrt(2.0), abs=1e-12)
    assert docs_ab[1].score == pytest.approx(1.0 / math.sqrt(2.0), abs=1e-12)


def test_bm25_exact_formula_duplicate_query_terms_and_empty_corpus() -> None:
    store, artifact = _build_synthetic_store_and_index(
        [
            ("d1", "alpha beta"),
            ("d2", "alpha alpha gamma delta"),
        ],
        stem=False,
    )
    k1, b = 1.2, 0.5
    retriever = MultiModelRetriever(
        index_artifact=artifact,
        document_store=store,
        model="bm25",
        top_k=10,
        k1=k1,
        b=b,
    )
    # N=2, dl(d1)=2, dl(d2)=4, avgdl=3.0
    # df(alpha)=2 -> idf = ln(1 + (2 - 2 + 0.5)/(2 + 0.5)) = ln(1 + 0.2) = ln(1.2)
    # Query "alpha alpha" counts "alpha" only once!
    idf_alpha = math.log1p(0.5 / 2.5)
    norm_d1 = k1 * (1.0 - b + b * 2.0 / 3.0)
    norm_d2 = k1 * (1.0 - b + b * 4.0 / 3.0)
    exp_d1 = idf_alpha * 1.0 * (k1 + 1.0) / (1.0 + norm_d1)
    exp_d2 = idf_alpha * 2.0 * (k1 + 1.0) / (2.0 + norm_d2)

    docs = retriever.search("alpha alpha")
    scores_by_id = {d.id: d.score for d in docs}
    assert scores_by_id["d1"] == pytest.approx(exp_d1, abs=1e-12)
    assert scores_by_id["d2"] == pytest.approx(exp_d2, abs=1e-12)

    # Empty corpus / avgdl == 0 guard
    empty_art = InvertedIndexBuilder(stem=False).run(
        [Document(id="empty", content="the and")]
    )["index_artifact"]
    empty_ret = MultiModelRetriever(index_artifact=empty_art, model="bm25")
    assert empty_ret.search("anything") == []


def test_retrieval_pipeline_serialization_hydration_and_runtime_overrides() -> None:
    store, artifact = _build_synthetic_store_and_index(
        [
            ("d1", "vitamin b12 deficiency"),
            ("d2", "statin cholesterol study"),
            ("d3", "vitamin c antioxidant"),
        ],
        stem=False,
    )
    stored_d1_before = store.storage["d1"]
    assert stored_d1_before.score is None

    pipeline = build_retrieval_pipeline(
        index_artifact=artifact,
        document_store=store,
        model="bm25",
        top_k=2,
    )
    assert isinstance(pipeline, Pipeline)
    assert {"query_preprocessor", "retriever", "evaluator"}.issubset(set(pipeline.graph.nodes))
    edges = {(u, v) for u, v, _ in pipeline.graph.edges}
    assert ("query_preprocessor", "retriever") in edges
    assert ("retriever", "evaluator") in edges

    # Full Pipeline to_dict / from_dict roundtrip (including InvertedIndexArtifact)
    reloaded = Pipeline.from_dict(pipeline.to_dict())
    assert isinstance(reloaded, Pipeline)

    for model in SUPPORTED_MODELS:
        out = reloaded.run(
            {
                "query_preprocessor": {"query": "vitamin"},
                "retriever": {"model": model, "top_k": 1},
                "evaluator": {"qrels": None, "k": 1},
            },
            include_outputs_from={"retriever", "evaluator"},
        )
        docs = out["evaluator"]["documents"]
        assert len(docs) == 1
        assert docs[0].id in {"d1", "d3"}
        assert docs[0].score is not None and docs[0].score > 0.0
        assert docs[0].content in {"vitamin b12 deficiency", "vitamin c antioxidant"}

    # Original InMemoryDocumentStore documents were NOT mutated with scores
    assert store.storage["d1"].score is None

    # document_store=None fallback still returns Documents with id & score
    no_store_res = run_retrieval_pipeline(
        index_artifact=artifact,
        document_store=None,
        query="vitamin",
        model="bm25",
        top_k=2,
    )
    assert len(no_store_res["documents"]) == 2
    assert len({d.id for d in no_store_res["documents"]}) == 2
    assert all(d.score is not None for d in no_store_res["documents"])

    # Stem mismatch rejected by build_retrieval_pipeline
    with pytest.raises(ValueError):
        build_retrieval_pipeline(artifact, store, stem=True)
    with pytest.raises(ValueError):
        run_retrieval_pipeline(artifact, store)
    with pytest.raises(ValueError):
        run_retrieval_pipeline(artifact, store, query="x", queries={"q1": "x"})
