"""Haystack Pipeline 1: Corpus lexical preprocessing."""

from __future__ import annotations

from pathlib import Path

from haystack import Document, Pipeline

from src.artifacts import save_preprocessed_documents
from src.components import LexicalPreprocessor
from src.data import BeIRDataset


def corpus_to_documents(dataset: BeIRDataset) -> list[Document]:
    """Convert a BeIRDataset corpus mapping into raw Haystack Documents."""
    if not isinstance(dataset, BeIRDataset):
        raise TypeError(f"Expected BeIRDataset, got {type(dataset).__name__}")

    documents: list[Document] = []
    for doc_id, entry in dataset.corpus.items():
        title = "" if entry.get("title") is None else str(entry.get("title"))
        text = "" if entry.get("text") is None else str(entry.get("text"))
        raw_text = f"{title} {text}".strip()
        documents.append(
            Document(
                id=str(doc_id),
                content=raw_text,
                meta={"title": title, "raw_text": raw_text},
            )
        )
    return documents


def build_preprocessing_pipeline(stem: bool = False) -> Pipeline:
    """Build the independent Haystack preprocessing Pipeline."""
    pipeline = Pipeline()
    pipeline.add_component("preprocessor", LexicalPreprocessor(stem=stem))
    return pipeline


def run_preprocessing_pipeline(
    dataset: BeIRDataset,
    stem: bool = False,
    output_path: str | Path | None = None,
) -> list[Document]:
    """Run the preprocessing pipeline over a BeIRDataset and optionally persist output."""
    input_documents = corpus_to_documents(dataset)
    pipeline = build_preprocessing_pipeline(stem=stem)
    result = pipeline.run({"preprocessor": {"documents": input_documents}})
    processed_docs: list[Document] = result["preprocessor"]["documents"]

    if output_path is not None:
        save_preprocessed_documents(processed_docs, output_path)

    return processed_docs
