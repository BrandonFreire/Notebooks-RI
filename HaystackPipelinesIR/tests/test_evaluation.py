"""Unit, artifact, and offline NFCorpus parity tests for evaluation and end-to-end pipelines."""

from __future__ import annotations

import math
from pathlib import Path
from statistics import mean

import pytest
from haystack import Document

from src.artifacts import (
    DOCUMENT_STORE_FILENAME,
    INDEX_ARTIFACT_FILENAME,
    PREPROCESSED_DOCS_FILENAME,
    load_preprocessed_docs,
    load_results,
    results_filename,
    save_preprocessed_docs,
    save_results,
)
from src.components import (
    MIN_RELEVANT_SCORE,
    IREvaluator,
    evaluate_rankings,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    summarize_metrics,
)
from src.config import BeIRDatasetConfig, PipelineConfig
from src.data import load_beir_dataset
from src.pipelines import (
    run_end_to_end,
    run_indexing_pipeline,
    run_preprocessing_pipeline,
    run_retrieval_pipeline,
)


def test_metric_functions_exact_math_and_edge_cases() -> None:
    assert MIN_RELEVANT_SCORE == 1

    judgments = {"d1": 2, "d2": 1, "d3": 0, "d4": 2}
    # Ranking shorter than k=10: P@10 still divides by 10!
    ranking = ["d1", "d3", "d2"]
    assert precision_at_k(ranking, judgments, k=10) == pytest.approx(2 / 10, abs=1e-12)
    assert recall_at_k(ranking, judgments, k=10) == pytest.approx(2 / 3, abs=1e-12)

    # Linear gain: score / log2(pos + 1), ideal positive scores sorted desc [:k]
    dcg = 2 / math.log2(2) + 0 / math.log2(3) + 1 / math.log2(4)
    idcg = 2 / math.log2(2) + 2 / math.log2(3) + 1 / math.log2(4)
    assert ndcg_at_k(ranking, judgments, k=10) == pytest.approx(dcg / idcg, abs=1e-12)

    # No relevant docs -> R@k == 0.0, NDCG@k == 0.0
    assert recall_at_k(["d3"], {"d3": 0}, k=5) == 0.0
    assert ndcg_at_k(["d3"], {"d3": 0}, k=5) == 0.0

    # Validation errors
    with pytest.raises(ValueError):
        precision_at_k(ranking, judgments, k=0)
    with pytest.raises(ValueError):
        precision_at_k(ranking, judgments, k=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        recall_at_k(["d1", "d1"], judgments, k=10)
    with pytest.raises(ValueError):
        ndcg_at_k(["d1", "d2", "d1"], judgments, k=2)
    with pytest.raises(TypeError):
        precision_at_k("d1", judgments, k=10)  # type: ignore[arg-type]


def test_evaluate_rankings_summarize_and_ir_evaluator() -> None:
    rankings = {
        "q2": ["d1", "d2"],
        "q1": ["d1"],
    }
    qrels = {
        "q2": {"d1": 2, "d2": 0},
        "q1": {"d1": 1},
        "q_missing": {"d1": 2},
        "q_zero_rel": {"d1": 0},
    }
    per_query = evaluate_rankings(rankings, qrels, k=10)
    assert list(per_query.keys()) == ["q1", "q2"]
    assert set(per_query["q1"].keys()) == {"P@10", "R@10", "NDCG@10"}

    summary = summarize_metrics(per_query)
    assert summary == {
        "P@10": pytest.approx(mean([0.1, 0.1])),
        "R@10": pytest.approx(mean([1.0, 1.0])),
        "NDCG@10": pytest.approx(mean([1.0, 1.0])),
    }

    with pytest.raises(ValueError):
        summarize_metrics({})

    evaluator = IREvaluator.from_dict(IREvaluator(k=10).to_dict())
    assert evaluator.k == 10

    docs = [Document(id="d1", content="doc 1", score=1.0)]
    # Single-query pass-through when qrels is None or {}
    assert evaluator.run(documents=docs, qrels=None) == {
        "documents": docs,
        "per_query": {},
        "summary": {},
    }
    assert evaluator.run(documents=docs, qrels={}) == {
        "documents": docs,
        "per_query": {},
        "summary": {},
    }

    # Single-query with query_id and non-empty qrels
    single_eval = evaluator.run(documents=docs, qrels={"q1": {"d1": 1}}, query_id="q1")
    assert single_eval["summary"]["NDCG@10"] == pytest.approx(1.0)

    # Single-query non-empty qrels without query_id -> ValueError
    with pytest.raises(ValueError):
        evaluator.run(documents=docs, qrels={"q1": {"d1": 1}})

    # Batch with 0 matching relevant queries -> ValueError
    with pytest.raises(ValueError):
        evaluator.run(rankings_by_query={"q1": ["d1"]}, qrels={"q_zero": {"d1": 0}})
    with pytest.raises(ValueError):
        evaluator.run(rankings_by_query={"q1": ["d1"]}, qrels={})


def test_results_and_preprocessed_aliases_persistence(tmp_path: Path) -> None:
    docs = [Document(id="d1", content="alpha", meta={"tokens": ["alpha"], "stem": False}, score=0.9)]
    docs_path = tmp_path / "docs.json"
    save_preprocessed_docs(docs, docs_path)
    loaded_docs = load_preprocessed_docs(docs_path)
    assert len(loaded_docs) == 1
    assert loaded_docs[0].id == "d1"

    res_path = tmp_path / results_filename("bm25")
    save_results(
        {
            "model": "bm25",
            "documents": docs,
            "summary": {"P@10": 0.1, "R@10": 1.0, "NDCG@10": 1.0},
        },
        res_path,
    )
    loaded = load_results(res_path)
    assert loaded["model"] == "bm25"
    assert loaded["documents"][0]["id"] == "d1"
    assert loaded["documents"][0]["score"] == pytest.approx(0.9)

    with pytest.raises(TypeError):
        save_results(["not-a-dict"], res_path)  # type: ignore[arg-type]
    bad = tmp_path / "list.json"
    bad.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ValueError):
        load_results(bad)


def test_nfcorpus_test_split_exact_baseline_parity_offline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    cfg = PipelineConfig.from_json(Path("configs/nfcorpus.json"))
    ds = load_beir_dataset(cfg.dataset)

    expected_targets = {
        (False, "tfidf"): (0.216718, 0.144307, 0.303339),
        (True, "tfidf"): (0.230960, 0.152620, 0.319321),
        (False, "bm25"): (0.221053, 0.151743, 0.311744),
        (True, "bm25"): (0.240557, 0.154931, 0.329736),
        (True, "jaccard"): (0.144892, 0.107239, 0.199089),
    }

    for stem in (False, True):
        docs = run_preprocessing_pipeline(ds, stem=stem)
        store, artifact = run_indexing_pipeline(docs)

        for model in ("tfidf", "bm25", "jaccard"):
            if (stem, model) not in expected_targets:
                continue
            res = run_retrieval_pipeline(
                index_artifact=artifact,
                document_store=store,
                queries=ds.queries,
                qrels=ds.qrels,
                model=model,
                top_k=10,
                k1=1.5,
                b=0.75,
            )
            assert len(res["per_query"]) == 323
            exp_p, exp_r, exp_ndcg = expected_targets[(stem, model)]
            assert res["summary"]["P@10"] == pytest.approx(exp_p, abs=1e-6)
            assert res["summary"]["R@10"] == pytest.approx(exp_r, abs=1e-6)
            assert res["summary"]["NDCG@10"] == pytest.approx(exp_ndcg, abs=1e-6)

            if model != "jaccard":
                # Also verify 4-decimal baseline table in PROJECT.md
                assert round(res["summary"]["P@10"], 4) == round(exp_p, 4)
                assert round(res["summary"]["R@10"], 4) == round(exp_r, 4)
                assert round(res["summary"]["NDCG@10"], 4) == round(exp_ndcg, 4)


def test_run_end_to_end_local_beir_swap_and_persistence(tmp_path: Path) -> None:
    beir_dir = tmp_path / "custom_beir"
    beir_dir.mkdir(parents=True)
    (beir_dir / "corpus.jsonl").write_text(
        "\n".join(
            [
                '{"_id": "D1", "title": "Statin", "text": "Statin therapy reduces risk"}',
                '{"_id": "D2", "title": "Vitamin", "text": "Vitamin B12 supplementation"}',
                '{"_id": "D3", "title": "Diet", "text": "Mediterranean diet heart health"}',
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (beir_dir / "queries.jsonl").write_text(
        "\n".join(
            [
                '{"_id": "Q1", "text": "statin risk"}',
                '{"_id": "Q2", "text": "vitamin b12"}',
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (beir_dir / "qrels").mkdir()
    (beir_dir / "qrels" / "dev.tsv").write_text(
        "query-id\tcorpus-id\tscore\nQ1\tD1\t2\nQ2\tD2\t1\n",
        encoding="utf-8",
    )

    cfg = PipelineConfig(
        dataset=BeIRDatasetConfig(name="custom-dev", split="dev", local_dir=str(beir_dir)),
        stem=True,
        top_k=10,
    )
    work_dir = tmp_path / "artifacts"
    all_out = run_end_to_end(cfg, model="all", work_dir=work_dir)

    assert all_out["dataset"] == "custom-dev"
    assert all_out["split"] == "dev"
    assert set(all_out["models"].keys()) == {"jaccard", "tfidf", "bm25"}
    for model in ("jaccard", "tfidf", "bm25"):
        assert all_out["models"][model]["summary"]["NDCG@10"] == pytest.approx(1.0)
        assert (work_dir / results_filename(model)).is_file()

    assert (work_dir / PREPROCESSED_DOCS_FILENAME).is_file()
    assert (work_dir / DOCUMENT_STORE_FILENAME).is_file()
    assert (work_dir / INDEX_ARTIFACT_FILENAME).is_file()
    assert (work_dir / "results.json").is_file()

    single_out = run_end_to_end(cfg, model="bm25", query="statin therapy")
    assert single_out["documents"][0].id == "D1"
    assert single_out["per_query"] == {}
    assert single_out["summary"] == {}

    with pytest.raises(ValueError):
        run_end_to_end(cfg, model="invalid")
