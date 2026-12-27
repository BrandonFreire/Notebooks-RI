"""Haystack Pipeline 2: Inverted index construction and document store persistence."""

from __future__ import annotations

from pathlib import Path

from haystack import Document, Pipeline
from haystack.components.writers import DocumentWriter
from haystack.document_stores.in_memory import InMemoryDocumentStore
from haystack.document_stores.types import DuplicatePolicy

from src.artifacts import save_indexing_artifacts
from src.components import InvertedIndexArtifact, InvertedIndexBuilder


def build_indexing_pipeline(
    document_store: InMemoryDocumentStore | None = None,
    stem: bool | None = None,
) -> tuple[Pipeline, InMemoryDocumentStore]:
    """Build the independent Haystack indexing Pipeline with DocumentWriter."""
    if document_store is not None and not isinstance(document_store, InMemoryDocumentStore):
        raise TypeError(
            f"Expected InMemoryDocumentStore or None, got {type(document_store).__name__}"
        )

    store = document_store if document_store is not None else InMemoryDocumentStore()
    pipeline = Pipeline()
    pipeline.add_component("index_builder", InvertedIndexBuilder(stem=stem))
    pipeline.add_component(
        "writer",
        DocumentWriter(document_store=store, policy=DuplicatePolicy.OVERWRITE),
    )
    pipeline.connect("index_builder.documents", "writer.documents")
    return pipeline, store


def run_indexing_pipeline(
    documents: list[Document],
    artifact_dir: str | Path | None = None,
    document_store: InMemoryDocumentStore | None = None,
    stem: bool | None = None,
) -> tuple[InMemoryDocumentStore, InvertedIndexArtifact]:
    """Run the indexing pipeline on Documents and optionally persist artifacts."""
    pipeline, store = build_indexing_pipeline(document_store=document_store, stem=stem)
    result = pipeline.run(
        {"index_builder": {"documents": documents}},
        include_outputs_from={"index_builder", "writer"},
    )
    index_artifact: InvertedIndexArtifact = result["index_builder"]["index_artifact"]

    if artifact_dir is not None:
        save_indexing_artifacts(store, index_artifact, artifact_dir)

    return store, index_artifact
