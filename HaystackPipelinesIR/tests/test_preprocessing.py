"""Unit and integration tests for lexical preprocessing and Pipeline 1."""

from __future__ import annotations

from pathlib import Path

import nltk
import pytest
from haystack import Document, Pipeline

from src.artifacts import load_preprocessed_documents
from src.components import (
    LexicalPreprocessor,
    alnum_pieces,
    ensure_nltk_resources,
    preprocess_text,
    preprocess_tokens,
    setup_nltk,
)
from src.config import PipelineConfig
from src.data import BeIRDataset, load_beir_dataset
from src.pipelines import (
    build_preprocessing_pipeline,
    corpus_to_documents,
    run_preprocessing_pipeline,
)


def test_ensure_nltk_resources_downloads_only_on_lookup_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert setup_nltk is ensure_nltk_resources

    downloads: list[tuple[str, bool]] = []
    monkeypatch.setattr(nltk.data, "find", lambda _path: "/fake/path")
    monkeypatch.setattr(
        nltk, "download", lambda pkg, quiet=False: downloads.append((pkg, quiet))
    )
    ensure_nltk_resources()
    assert downloads == []

    def missing_stopwords(path: str) -> str:
        if "stopwords" in path:
            raise LookupError("missing")
        return "/fake/punkt"

    monkeypatch.setattr(nltk.data, "find", missing_stopwords)
    ensure_nltk_resources()
    assert downloads == [("stopwords", True)]


def test_alnum_pieces_cases() -> None:
    assert alnum_pieces("vitamin") == ["vitamin"]
    assert alnum_pieces("b12") == ["b12"]
    assert alnum_pieces("5") == ["5"]
    assert alnum_pieces("n't") == []
    assert alnum_pieces("beta-carotene") == ["beta", "carotene"]
    assert alnum_pieces("foo_bar") == ["foo", "bar"]
    assert alnum_pieces("5,000") == ["5", "000"]
    assert alnum_pieces("...") == []


def test_preprocess_tokens_exact_notebook_sentence_parity() -> None:
    sentence = (
        "Do Cholesterol Statin Drugs Cause Breast Cancer? "
        "Vitamin B12 and beta-carotene intake in 5,000 women."
    )
    assert preprocess_tokens(sentence, stem=False) == [
        "cholesterol",
        "statin",
        "drugs",
        "cause",
        "breast",
        "cancer",
        "vitamin",
        "b12",
        "beta",
        "carotene",
        "intake",
        "5",
        "000",
        "women",
    ]
    assert preprocess_tokens(sentence, stem=True) == [
        "cholesterol",
        "statin",
        "drug",
        "caus",
        "breast",
        "cancer",
        "vitamin",
        "b12",
        "beta",
        "caroten",
        "intak",
        "5",
        "000",
        "women",
    ]
    assert preprocess_text(sentence, True) == preprocess_tokens(sentence, stem=True)


def test_preprocess_tokens_edge_cases_and_stopword_order() -> None:
    assert preprocess_tokens("") == []
    assert preprocess_tokens("   \n\t  ") == []
    assert preprocess_tokens(None) == []
    assert preprocess_tokens("...") == []
    assert preprocess_tokens("the and of in to") == []
    assert preprocess_tokens("don't isn't didn't") == []
    # word_tokenize("won't") -> ["wo", "n't"]; "n't" is dropped, "wo" is not a stopword
    assert preprocess_tokens("won't") == ["wo"]

    # Stopwords must be filtered BEFORE stemming ('does' dropped, not stemmed to 'doe')
    assert preprocess_tokens("doesn't study", stem=False) == ["study"]
    assert preprocess_tokens("doesn't study", stem=True) == ["studi"]
    assert preprocess_tokens("does having being studies", stem=True) == ["studi"]

    assert preprocess_tokens("foo_bar beta-carotene COVID-19 b12 5,000") == [
        "foo",
        "bar",
        "beta",
        "carotene",
        "covid",
        "19",
        "b12",
        "5",
        "000",
    ]

    with pytest.raises(TypeError):
        preprocess_tokens("hello", stem="yes")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        preprocess_tokens(123)  # type: ignore[arg-type]


def test_lexical_preprocessor_component_and_immutability() -> None:
    with pytest.raises(TypeError):
        LexicalPreprocessor(stem="yes")  # type: ignore[arg-type]

    comp = LexicalPreprocessor(stem=False)

    doc_title_prefix = Document(
        id="d1",
        content="Beta-carotene intake",
        meta={"title": "Beta-carotene", "source": "synthetic"},
    )
    doc_separate_title = Document(
        id="d2",
        content="Breast cancer risk",
        meta={"title": "Statin study"},
    )
    doc_meta_text = Document(
        id="d3",
        content="",
        meta={"title": "Vitamin B12", "text": "intake"},
    )
    doc_only_title = Document(
        id="d4",
        content="",
        meta={"title": "Only title"},
    )
    doc_explicit_raw = Document(
        id="d5",
        content="ignored content",
        meta={"title": "Title", "raw_text": "Explicit raw tokens"},
    )

    out = comp.run(
        [
            doc_title_prefix,
            doc_separate_title,
            doc_meta_text,
            doc_only_title,
            doc_explicit_raw,
        ]
    )["documents"]

    # Input documents were not mutated
    assert doc_title_prefix.content == "Beta-carotene intake"
    assert "tokens" not in doc_title_prefix.meta

    assert out[0].meta["raw_text"] == "Beta-carotene intake"
    assert out[0].meta["tokens"] == ["beta", "carotene", "intake"]
    assert out[0].content == "beta carotene intake"
    assert out[0].meta["source"] == "synthetic"
    assert out[0].meta["stem"] is False

    assert out[1].meta["raw_text"] == "Statin study Breast cancer risk"
    assert out[1].meta["tokens"] == ["statin", "study", "breast", "cancer", "risk"]

    assert out[2].meta["raw_text"] == "Vitamin B12 intake"
    assert out[2].meta["tokens"] == ["vitamin", "b12", "intake"]

    assert out[3].meta["raw_text"] == "Only title"
    assert out[3].meta["tokens"] == ["title"]

    assert out[4].meta["raw_text"] == "Explicit raw tokens"
    assert out[4].meta["tokens"] == ["explicit", "raw", "tokens"]

    empty_id_doc = Document(id="tmp", content="text")
    object.__setattr__(empty_id_doc, "id", "")
    with pytest.raises(ValueError):
        comp.run([empty_id_doc])
    with pytest.raises(ValueError):
        comp.run([Document(id="   ", content="text")])
    with pytest.raises(TypeError):
        comp.run(["not a document"])  # type: ignore[list-item]


def test_preprocessing_pipeline_serialization_and_runner(tmp_path: Path) -> None:
    pipeline = build_preprocessing_pipeline(stem=True)
    assert isinstance(pipeline, Pipeline)
    assert "preprocessor" in pipeline.graph.nodes

    serialized = pipeline.to_dict()
    reloaded = Pipeline.from_dict(serialized)
    assert isinstance(reloaded, Pipeline)

    dataset = BeIRDataset(
        name="synthetic",
        split="test",
        corpus={
            "doc-1": {"title": "Statin Drugs", "text": "Cause cancer studies"},
            "doc-2": {"title": "", "text": "the and of"},
        },
        queries={"q-1": "statin"},
        qrels={"q-1": {"doc-1": 1}},
    )
    raw_docs = corpus_to_documents(dataset)
    assert [d.id for d in raw_docs] == ["doc-1", "doc-2"]
    assert raw_docs[0].content == "Statin Drugs Cause cancer studies"

    reloaded_out = reloaded.run({"preprocessor": {"documents": raw_docs}})["preprocessor"]["documents"]
    assert reloaded_out[0].meta["tokens"] == ["statin", "drug", "caus", "cancer", "studi"]
    assert reloaded_out[1].meta["tokens"] == []
    assert reloaded_out[1].content == ""

    out_file = tmp_path / "nested" / "preprocessed_docs.json"
    docs = run_preprocessing_pipeline(dataset, stem=True, output_path=out_file)
    assert out_file.is_file()
    loaded_docs = load_preprocessed_documents(out_file)
    assert loaded_docs == docs

    with pytest.raises(TypeError):
        corpus_to_documents({"corpus": {}})  # type: ignore[arg-type]


def test_preprocessing_pipeline_nfcorpus_offline_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    cfg = PipelineConfig.from_json(Path("configs/nfcorpus.json")).dataset
    nf_ds = load_beir_dataset(cfg)

    out_file = tmp_path / "nfcorpus" / "preprocessed_docs.json"
    docs = run_preprocessing_pipeline(nf_ds, stem=True, output_path=out_file)

    assert len(docs) == 3633
    assert out_file.is_file()
    loaded = load_preprocessed_documents(out_file)
    assert loaded == docs

    by_id = {doc.id: doc for doc in docs}
    assert "MED-10" in by_id
    assert by_id["MED-10"].meta["stem"] is True
    assert by_id["MED-10"].meta["tokens"].count("statin") == 12
    assert sum(len(doc.meta["tokens"]) for doc in docs) == 602372
    assert all(len(doc.meta["tokens"]) > 0 for doc in docs)
