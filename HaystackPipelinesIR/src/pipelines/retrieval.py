"""Haystack Pipeline 3: Multi-model retrieval, evaluation, and end-to-end orchestration."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from haystack import Pipeline
from haystack.document_stores.in_memory import InMemoryDocumentStore

from src.artifacts import (
    PREPROCESSED_DOCS_FILENAME,
    results_filename,
    save_results,
)
from src.components import (
    MIN_RELEVANT_SCORE,
    SUPPORTED_MODELS,
    InvertedIndexArtifact,
    IREvaluator,
    LexicalQueryPreprocessor,
    MultiModelRetriever,
)
from src.config import PipelineConfig
from src.data import BeIRDataset, load_beir_dataset
from src.pipelines.indexing import run_indexing_pipeline
from src.pipelines.preprocessing import run_preprocessing_pipeline


def build_retrieval_pipeline(
    index_artifact: InvertedIndexArtifact,
    document_store: InMemoryDocumentStore | None = None,
    model: str = "bm25",
    top_k: int = 10,
    k1: float = 1.5,
    b: float = 0.75,
    stem: bool | None = None,
) -> Pipeline:
    """Build the independent Haystack retrieval and evaluation Pipeline."""
    retriever = MultiModelRetriever(
        index_artifact=index_artifact,
        document_store=document_store,
        model=model,
        top_k=top_k,
        k1=k1,
        b=b,
        stem=stem,
    )
    query_preprocessor = LexicalQueryPreprocessor(stem=index_artifact.stem)
    evaluator = IREvaluator(k=top_k)

    pipeline = Pipeline()
    pipeline.add_component("query_preprocessor", query_preprocessor)
    pipeline.add_component("retriever", retriever)
    pipeline.add_component("evaluator", evaluator)

    pipeline.connect("query_preprocessor.query_tokens", "retriever.query_tokens")
    pipeline.connect("query_preprocessor.queries_tokens", "retriever.queries_tokens")
    pipeline.connect("retriever.documents", "evaluator.documents")
    pipeline.connect("retriever.rankings_by_query", "evaluator.rankings_by_query")
    return pipeline


def run_retrieval_pipeline(
    index_artifact: InvertedIndexArtifact,
    document_store: InMemoryDocumentStore | None = None,
    query: str | None = None,
    queries: Mapping[str, str] | None = None,
    qrels: Mapping[str, Mapping[str, int]] | None = None,
    model: str = "bm25",
    top_k: int = 10,
    k1: float = 1.5,
    b: float = 0.75,
    stem: bool | None = None,
    query_id: str | None = None,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run the retrieval & evaluation pipeline in single-query or batch split mode."""
    if (query is None) == (queries is None):
        raise ValueError("Provide exactly one of 'query' or 'queries'.")

    pipeline = build_retrieval_pipeline(
        index_artifact=index_artifact,
        document_store=document_store,
        model=model,
        top_k=top_k,
        k1=k1,
        b=b,
        stem=stem,
    )

    if query is not None:
        raw_out = pipeline.run(
            {
                "query_preprocessor": {"query": query},
                "retriever": {"model": model, "top_k": top_k},
                "evaluator": {
                    "qrels": {qid: dict(rels) for qid, rels in qrels.items()}
                    if qrels is not None
                    else None,
                    "query_id": query_id,
                    "k": top_k,
                },
            },
            include_outputs_from={"retriever", "evaluator"},
        )
        evaluator_out = raw_out["evaluator"]
        payload: dict[str, Any] = {
            "model": model,
            "stem": index_artifact.stem,
            "top_k": top_k,
            "documents": evaluator_out["documents"],
            "per_query": evaluator_out["per_query"],
            "summary": evaluator_out["summary"],
        }
    else:
        assert queries is not None
        if not isinstance(queries, Mapping):
            raise TypeError(f"queries must be a Mapping[str, str], got {type(queries).__name__}")

        if qrels is not None:
            if not isinstance(qrels, Mapping):
                raise TypeError(f"qrels must be a Mapping, got {type(qrels).__name__}")
            eval_queries = {
                qid: queries[qid]
                for qid in sorted(qrels)
                if qid in queries
                and any(score >= MIN_RELEVANT_SCORE for score in qrels[qid].values())
            }
            if not eval_queries:
                raise ValueError(
                    "No queries in qrels matched queries with at least one relevant document (score >= 1)."
                )
            qrels_payload: dict[str, dict[str, int]] | None = {
                qid: dict(qrels[qid]) for qid in eval_queries
            }
        else:
            eval_queries = dict(queries)
            qrels_payload = None

        raw_out = pipeline.run(
            {
                "query_preprocessor": {"queries": eval_queries},
                "retriever": {"model": model, "top_k": top_k},
                "evaluator": {"qrels": qrels_payload, "k": top_k},
            },
            include_outputs_from={"retriever", "evaluator"},
        )
        retriever_out = raw_out["retriever"]
        evaluator_out = raw_out["evaluator"]
        payload = {
            "model": model,
            "stem": index_artifact.stem,
            "top_k": top_k,
            "documents": evaluator_out["documents"],
            "rankings_by_query": retriever_out["rankings_by_query"] or {},
            "per_query": evaluator_out["per_query"],
            "summary": evaluator_out["summary"],
        }

    if output_path is not None:
        save_results(payload, output_path)

    return payload


def run_end_to_end(
    config: PipelineConfig | None = None,
    model: str = "bm25",
    query: str | None = None,
    work_dir: Path | str | None = None,
    dataset: BeIRDataset | None = None,
) -> dict[str, Any]:
    """Execute Preprocessing -> Indexing -> Retrieval & Evaluation end-to-end."""
    cfg = PipelineConfig() if config is None else config
    if not isinstance(cfg, PipelineConfig):
        raise TypeError(f"Expected PipelineConfig or None, got {type(cfg).__name__}")

    if not isinstance(model, str) or (model != "all" and model not in SUPPORTED_MODELS):
        raise ValueError(
            f"Unsupported model {model!r}; expected 'all' or one of {SUPPORTED_MODELS}."
        )

    ds = load_beir_dataset(cfg.dataset) if dataset is None else dataset
    if not isinstance(ds, BeIRDataset):
        raise TypeError(f"Expected BeIRDataset, got {type(ds).__name__}")

    work_root = Path(work_dir) if work_dir is not None else None
    pre_out = (work_root / PREPROCESSED_DOCS_FILENAME) if work_root is not None else None

    preprocessed_docs = run_preprocessing_pipeline(ds, stem=cfg.stem, output_path=pre_out)
    store, artifact = run_indexing_pipeline(
        preprocessed_docs,
        artifact_dir=work_root,
        stem=cfg.stem,
    )

    eval_queries = None if query is not None else ds.queries
    eval_qrels = None if query is not None else ds.qrels

    if model == "all":
        models_out: dict[str, dict[str, Any]] = {}
        for m in SUPPORTED_MODELS:
            out_file = (work_root / results_filename(m)) if work_root is not None else None
            models_out[m] = run_retrieval_pipeline(
                index_artifact=artifact,
                document_store=store,
                query=query,
                queries=eval_queries,
                qrels=eval_qrels,
                model=m,
                top_k=cfg.top_k,
                k1=cfg.bm25_k1,
                b=cfg.bm25_b,
                stem=cfg.stem,
                output_path=out_file,
            )
        combined: dict[str, Any] = {
            "dataset": ds.name,
            "split": ds.split,
            "model": "all",
            "stem": cfg.stem,
            "top_k": cfg.top_k,
            "models": models_out,
        }
        if work_root is not None:
            save_results(combined, work_root / "results.json")
        return combined

    out_file = (work_root / results_filename(model)) if work_root is not None else None
    result = run_retrieval_pipeline(
        index_artifact=artifact,
        document_store=store,
        query=query,
        queries=eval_queries,
        qrels=eval_qrels,
        model=model,
        top_k=cfg.top_k,
        k1=cfg.bm25_k1,
        b=cfg.bm25_b,
        stem=cfg.stem,
        output_path=out_file,
    )
    result["dataset"] = ds.name
    result["split"] = ds.split
    if work_root is not None:
        save_results(result, work_root / "results.json")
    return result
