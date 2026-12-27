"""Persistence helpers for pipeline intermediate artifacts and JSON outputs."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from haystack import Document
from haystack.document_stores.errors import DocumentStoreError
from haystack.document_stores.in_memory import InMemoryDocumentStore

from src.components.indexer import InvertedIndexArtifact

PREPROCESSED_DOCS_FILENAME = "preprocessed_docs.json"
DOCUMENT_STORE_FILENAME = "document_store.json"
INDEX_ARTIFACT_FILENAME = "index_artifact.json"


def save_json(payload: Any, path: str | Path) -> Path:
    """Serialize a JSON-compatible payload to disk, creating parent directories."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return out_path


def load_json(path: str | Path) -> Any:
    """Load JSON from disk, raising FileNotFoundError if missing or ValueError if corrupt."""
    src_path = Path(path)
    if not src_path.exists():
        raise FileNotFoundError(f"JSON file not found: {src_path}")
    try:
        return json.loads(src_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Corrupt JSON in {src_path}: {exc}") from exc


def save_preprocessed_documents(documents: Sequence[Document], path: str | Path) -> Path:
    """Save preprocessed Haystack Documents as a JSON list via flatten=False."""
    payload: list[dict[str, Any]] = []
    for doc in documents:
        if not isinstance(doc, Document):
            raise TypeError(f"Expected haystack.Document, got {type(doc).__name__}")
        payload.append(doc.to_dict(flatten=False))
    return save_json(payload, path)


def load_preprocessed_documents(path: str | Path) -> list[Document]:
    """Load preprocessed Haystack Documents from JSON."""
    payload = load_json(path)
    if not isinstance(payload, list):
        raise ValueError(
            f"Expected JSON list of serialized Documents in {path}, got {type(payload).__name__}"
        )

    documents: list[Document] = []
    for idx, item in enumerate(payload):
        if not isinstance(item, Mapping):
            raise ValueError(
                f"Expected JSON object at index {idx} in {path}, got {type(item).__name__}"
            )
        doc_id = item.get("id")
        if not isinstance(doc_id, str) or not doc_id.strip():
            raise ValueError(f"Document at index {idx} in {path} is missing a valid string 'id'.")
        try:
            documents.append(Document.from_dict(dict(item)))
        except (TypeError, KeyError, ValueError) as exc:
            raise ValueError(f"Invalid serialized Document at index {idx} in {path}: {exc}") from exc
    return documents


def save_index_artifact(artifact: InvertedIndexArtifact, path: str | Path) -> Path:
    """Persist an InvertedIndexArtifact to JSON."""
    if not isinstance(artifact, InvertedIndexArtifact):
        raise TypeError(
            f"Expected InvertedIndexArtifact, got {type(artifact).__name__}"
        )
    return save_json(artifact.to_dict(), path)


def load_index_artifact(path: str | Path) -> InvertedIndexArtifact:
    """Load an InvertedIndexArtifact from JSON."""
    payload = load_json(path)
    if not isinstance(payload, Mapping):
        raise ValueError(
            f"Expected JSON object for InvertedIndexArtifact in {path}, got {type(payload).__name__}"
        )
    return InvertedIndexArtifact.from_dict(payload)


def save_document_store(document_store: InMemoryDocumentStore, path: str | Path) -> Path:
    """Persist an InMemoryDocumentStore to disk, creating parent directories first."""
    if not isinstance(document_store, InMemoryDocumentStore):
        raise TypeError(
            f"Expected InMemoryDocumentStore, got {type(document_store).__name__}"
        )
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    document_store.save_to_disk(str(out_path))
    return out_path


def load_document_store(path: str | Path) -> InMemoryDocumentStore:
    """Load an InMemoryDocumentStore from disk."""
    src_path = Path(path)
    if not src_path.exists():
        raise FileNotFoundError(f"Document store file not found: {src_path}")
    try:
        return InMemoryDocumentStore.load_from_disk(str(src_path))
    except (DocumentStoreError, json.JSONDecodeError, TypeError, ValueError, KeyError) as exc:
        raise ValueError(f"Invalid InMemoryDocumentStore file {src_path}: {exc}") from exc


def save_indexing_artifacts(
    document_store: InMemoryDocumentStore,
    artifact: InvertedIndexArtifact,
    artifact_dir: str | Path,
) -> tuple[Path, Path]:
    """Save both document_store.json and index_artifact.json inside artifact_dir."""
    root = Path(artifact_dir)
    root.mkdir(parents=True, exist_ok=True)
    store_path = save_document_store(document_store, root / DOCUMENT_STORE_FILENAME)
    artifact_path = save_index_artifact(artifact, root / INDEX_ARTIFACT_FILENAME)
    return store_path, artifact_path


def load_indexing_artifacts(
    artifact_dir: str | Path,
) -> tuple[InMemoryDocumentStore, InvertedIndexArtifact]:
    """Load both document_store.json and index_artifact.json from artifact_dir."""
    root = Path(artifact_dir)
    store = load_document_store(root / DOCUMENT_STORE_FILENAME)
    artifact = load_index_artifact(root / INDEX_ARTIFACT_FILENAME)
    return store, artifact


save_preprocessed_docs = save_preprocessed_documents
load_preprocessed_docs = load_preprocessed_documents


def results_filename(model: str) -> str:
    """Return the standard JSON filename for a retrieval model's results."""
    return f"results_{model}.json"


def _serialize_results_value(value: Any) -> Any:
    if isinstance(value, Document):
        return value.to_dict(flatten=False)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _serialize_results_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_serialize_results_value(item) for item in value]
    return value


def save_results(results: Mapping[str, Any], path: str | Path) -> Path:
    """Persist retrieval/evaluation results to JSON, serializing any Haystack Documents."""
    if not isinstance(results, Mapping):
        raise TypeError(f"Expected Mapping for results, got {type(results).__name__}")
    serialized = _serialize_results_value(results)
    return save_json(serialized, path)


def load_results(path: str | Path) -> dict[str, Any]:
    """Load saved retrieval/evaluation results from JSON."""
    payload = load_json(path)
    if not isinstance(payload, dict):
        raise ValueError(
            f"Expected JSON object for retrieval results in {path}, got {type(payload).__name__}"
        )
    return payload
