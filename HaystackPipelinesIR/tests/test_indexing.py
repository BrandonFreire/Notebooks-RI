"""Unit and integration tests for inverted indexing, artifacts, and Pipeline 2."""

from __future__ import annotations

from pathlib import Path

import pytest
from haystack import Document, Pipeline
from haystack.document_stores.in_memory import InMemoryDocumentStore

from src.artifacts import (
    DOCUMENT_STORE_FILENAME,
    INDEX_ARTIFACT_FILENAME,
    load_document_store,
    load_index_artifact,
    load_indexing_artifacts,
    load_json,
    load_preprocessed_documents,
    save_document_store,
    save_index_artifact,
    save_indexing_artifacts,
    save_json,
    save_preprocessed_documents,
)
from src.components import InvertedIndexArtifact, InvertedIndexBuilder
from src.config import PipelineConfig
from src.data import load_beir_dataset
from src.pipelines import (
    build_indexing_pipeline,
    run_indexing_pipeline,
    run_preprocessing_pipeline,
)


def test_inverted_index_artifact_validation_and_roundtrip() -> None:
    artifact = InvertedIndexArtifact(
        stem=True,
        N=2,
        postings={"statin": {"d1": 2, "d2": 1}, "cancer": {"d1": 1}},
        df={"statin": 2, "cancer": 1},
        doc_lengths={"d1": 3, "d2": 1},
    )
    assert artifact.vocab_size == 2
    assert artifact.mean_doc_length == pytest.approx(2.0)

    roundtrip = InvertedIndexArtifact.from_dict(artifact.to_dict())
    assert roundtrip == artifact

    empty = InvertedIndexArtifact(stem=False, N=0, postings={}, df={}, doc_lengths={})
    assert empty.vocab_size == 0
    assert empty.mean_doc_length == 0.0

    with pytest.raises(TypeError):
        InvertedIndexArtifact(stem="true", N=0, postings={}, df={}, doc_lengths={})  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        InvertedIndexArtifact(stem=False, N=1, postings={}, df={}, doc_lengths={})
    with pytest.raises(ValueError):
        InvertedIndexArtifact(
            stem=False,
            N=1,
            postings={"a": {"d1": 1}},
            df={"a": 2},
            doc_lengths={"d1": 1},
        )
    with pytest.raises(ValueError):
        InvertedIndexArtifact(
            stem=False,
            N=1,
            postings={"a": {"unknown": 1}},
            df={"a": 1},
            doc_lengths={"d1": 1},
        )
    with pytest.raises(ValueError):
        InvertedIndexArtifact(
            stem=False,
            N=1,
            postings={"a": {"d1": 0}},
            df={"a": 1},
            doc_lengths={"d1": 0},
        )
    with pytest.raises(ValueError):
        InvertedIndexArtifact.from_dict({"stem": False, "N": 0})


def test_inverted_index_builder_token_reuse_fallback_and_validation() -> None:
    with pytest.raises(TypeError):
        InvertedIndexBuilder(stem="false")  # type: ignore[arg-type]

    # Uses meta['tokens'] verbatim without re-tokenizing doc.content
    builder = InvertedIndexBuilder()
    pre_doc = Document(
        id="d1",
        content="completely different words that must not be tokenized",
        meta={"tokens": ["custom", "token", "custom"], "stem": False},
    )
    out = builder.run([pre_doc])
    artifact: InvertedIndexArtifact = out["index_artifact"]
    assert artifact.stem is False
    assert artifact.N == 1
    assert artifact.df == {"custom": 1, "token": 1}
    assert artifact.postings == {"custom": {"d1": 2}, "token": {"d1": 1}}
    assert artifact.doc_lengths == {"d1": 3}

    # Fallback to preprocessing when meta['tokens'] is absent
    raw_doc = Document(id="d2", content="Statin drugs cause cancer")
    meta_only_doc = Document(id="d3", content="", meta={"title": "Vitamin B12", "text": "intake"})
    empty_tokens_doc = Document(id="empty", content="the and of")
    fallback_builder = InvertedIndexBuilder(stem=True)
    fb_artifact = fallback_builder.run([raw_doc, meta_only_doc, empty_tokens_doc])["index_artifact"]
    assert fb_artifact.stem is True
    assert fb_artifact.N == 3
    assert fb_artifact.doc_lengths == {"d2": 4, "d3": 3, "empty": 0}
    assert fb_artifact.df["statin"] == 1
    assert fb_artifact.df["drug"] == 1
    assert fb_artifact.df["b12"] == 1

    # Empty document list
    empty_artifact = fallback_builder.run([])["index_artifact"]
    assert empty_artifact == InvertedIndexArtifact(
        stem=True, N=0, postings={}, df={}, doc_lengths={}
    )

    # Validation errors
    empty_id_doc = Document(id="tmp", content="abc")
    object.__setattr__(empty_id_doc, "id", "")
    with pytest.raises(ValueError):
        builder.run([empty_id_doc])
    with pytest.raises(ValueError):
        builder.run([Document(id="   ", content="abc")])
    with pytest.raises(ValueError, match="Mixed 'stem'"):
        builder.run(
            [
                Document(id="a", content="x", meta={"stem": True}),
                Document(id="b", content="y", meta={"stem": False}),
            ]
        )
    with pytest.raises(ValueError, match="does not match"):
        InvertedIndexBuilder(stem=False).run(
            [Document(id="a", content="x", meta={"stem": True})]
        )
    with pytest.raises(TypeError):
        builder.run([Document(id="a", content="x", meta={"stem": "yes"})])
    with pytest.raises(TypeError):
        builder.run([Document(id="a", content="x", meta={"tokens": "not-a-list"})])
    with pytest.raises(TypeError):
        builder.run([Document(id="a", content="x", meta={"tokens": [123]})])


def test_indexing_pipeline_duplicates_overwrite_and_serialization(tmp_path: Path) -> None:
    pipeline, store = build_indexing_pipeline()
    assert isinstance(pipeline, Pipeline)
    assert isinstance(store, InMemoryDocumentStore)
    assert "index_builder" in pipeline.graph.nodes
    assert "writer" in pipeline.graph.nodes
    assert (
        "index_builder",
        "writer",
        "documents/documents",
    ) in set(pipeline.graph.edges)

    # Pipeline serialization roundtrip
    reloaded_pipeline = Pipeline.from_dict(pipeline.to_dict())
    assert isinstance(reloaded_pipeline, Pipeline)

    # Duplicate doc.id within the same batch: last-wins matching DuplicatePolicy.OVERWRITE
    dup_docs = [
        Document(id="d1", content="alpha beta", meta={"tokens": ["alpha", "beta"], "stem": False}),
        Document(id="d1", content="gamma", meta={"tokens": ["gamma"], "stem": False}),
    ]
    out_store, artifact = run_indexing_pipeline(dup_docs, artifact_dir=tmp_path / "nested_idx")
    assert artifact.N == 1
    assert out_store.count_documents() == 1
    assert artifact.df == {"gamma": 1}
    assert "alpha" not in artifact.postings
    assert artifact.doc_lengths == {"d1": 1}

    # Re-running against existing store overwrites instead of raising DuplicateDocumentError
    updated = [Document(id="d1", content="delta", meta={"tokens": ["delta"], "stem": False})]
    out_store_2, artifact_2 = run_indexing_pipeline(updated, document_store=out_store)
    assert out_store_2 is out_store
    assert out_store_2.count_documents() == 1
    assert artifact_2.df == {"delta": 1}

    loaded_store, loaded_artifact = load_indexing_artifacts(tmp_path / "nested_idx")
    assert loaded_store.count_documents() == 1
    assert loaded_artifact == artifact


def test_artifacts_persistence_and_error_handling(tmp_path: Path) -> None:
    json_path = tmp_path / "a" / "b" / "data.json"
    save_json({"k": 1}, json_path)
    assert load_json(json_path) == {"k": 1}

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupt JSON"):
        load_json(bad_json)
    with pytest.raises(FileNotFoundError):
        load_json(tmp_path / "missing.json")

    docs_path = tmp_path / "docs" / "preprocessed_docs.json"
    docs = [Document(id="d1", content="alpha", meta={"tokens": ["alpha"], "stem": False})]
    save_preprocessed_documents(docs, docs_path)
    assert load_preprocessed_documents(docs_path) == docs

    bad_docs = tmp_path / "bad_docs.json"
    save_json({"not": "a list"}, bad_docs)
    with pytest.raises(ValueError):
        load_preprocessed_documents(bad_docs)

    save_json([{"content": "missing id"}], bad_docs)
    with pytest.raises(ValueError):
        load_preprocessed_documents(bad_docs)

    store = InMemoryDocumentStore()
    store.write_documents(docs)
    nested_store_path = tmp_path / "deep" / "dir" / DOCUMENT_STORE_FILENAME
    save_document_store(store, nested_store_path)
    assert load_document_store(nested_store_path).count_documents() == 1

    with pytest.raises(FileNotFoundError):
        load_document_store(tmp_path / "no_store.json")
    with pytest.raises(ValueError):
        load_document_store(bad_json)

    artifact = InvertedIndexArtifact(
        stem=False,
        N=1,
        postings={"alpha": {"d1": 1}},
        df={"alpha": 1},
        doc_lengths={"d1": 1},
    )
    art_path = tmp_path / "deep" / "dir" / INDEX_ARTIFACT_FILENAME
    save_index_artifact(artifact, art_path)
    assert load_index_artifact(art_path) == artifact

    save_indexing_artifacts(store, artifact, tmp_path / "bundle")
    loaded_store, loaded_art = load_indexing_artifacts(tmp_path / "bundle")
    assert loaded_store.count_documents() == 1
    assert loaded_art == artifact

    with pytest.raises(TypeError):
        save_preprocessed_documents(["bad"], tmp_path / "x.json")  # type: ignore[list-item]
    with pytest.raises(TypeError):
        save_index_artifact({}, tmp_path / "x.json")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        save_document_store({}, tmp_path / "x.json")  # type: ignore[arg-type]


def test_indexing_pipeline_nfcorpus_offline_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    cfg = PipelineConfig.from_json(Path("configs/nfcorpus.json")).dataset
    nf_ds = load_beir_dataset(cfg)

    # 1) Unstemmed parity (Cell 9 of main:examen1bim.ipynb)
    docs_unstemmed = run_preprocessing_pipeline(nf_ds, stem=False)
    store_u, art_u = run_indexing_pipeline(docs_unstemmed)
    assert art_u.stem is False
    assert art_u.N == 3633
    assert store_u.count_documents() == 3633
    assert art_u.vocab_size == 26341
    assert sum(art_u.doc_lengths.values()) == 602372
    assert round(art_u.mean_doc_length, 1) == 165.8
    assert art_u.df["statin"] == 16
    assert art_u.df["statins"] == 22
    assert art_u.df["cancer"] == 741
    assert art_u.df["cancers"] == 176
    assert art_u.df["diets"] == 293
    assert art_u.df["dietary"] == 1029

    # 2) Stemmed parity + disk persistence roundtrip
    docs_stemmed = run_preprocessing_pipeline(nf_ds, stem=True)
    art_dir = tmp_path / "nfcorpus_index"
    store_s, art_s = run_indexing_pipeline(docs_stemmed, artifact_dir=art_dir)
    assert art_s.stem is True
    assert art_s.N == 3633
    assert store_s.count_documents() == 3633
    assert art_s.vocab_size == 19050
    assert sum(art_s.doc_lengths.values()) == 602372
    assert round(art_s.mean_doc_length, 1) == 165.8
    assert art_s.df["statin"] == 27
    assert art_s.postings["statin"]["MED-10"] == 12
    assert art_s.postings["statin"]["MED-14"] == 6
    assert art_s.postings["statin"]["MED-870"] == 1
    assert art_s.postings["statin"]["MED-1193"] == 11
    assert art_s.postings["statin"]["MED-1207"] == 2

    reloaded_store, reloaded_art = load_indexing_artifacts(art_dir)
    assert reloaded_store.count_documents() == 3633
    assert reloaded_art == art_s
