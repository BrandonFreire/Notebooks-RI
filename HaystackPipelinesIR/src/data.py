"""Generic BeIR dataset loader supporting Hugging Face repos and local directories."""

from __future__ import annotations

import csv
import json
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from huggingface_hub import HfApi, constants, hf_hub_download, snapshot_download
from huggingface_hub.errors import (
    HfHubHTTPError,
    LocalEntryNotFoundError,
    OfflineModeIsEnabled,
)

from src.config import BeIRDatasetConfig


@dataclass(frozen=True)
class BeIRDataset:
    """In-memory representation of a BeIR corpus, queries, and split qrels."""

    name: str
    split: str
    corpus: dict[str, dict[str, str]]  # doc_id -> {"title": str, "text": str}
    queries: dict[str, str]  # query_id -> str
    qrels: dict[str, dict[str, int]]  # query_id -> {doc_id: int}


def _safe_str(value: Any) -> str:
    return "" if value is None else str(value)


def _iter_rows(path: Path) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pq.read_table(path).to_pylist()
    if suffix == ".jsonl":
        rows: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as handle:
            for line_no, raw_line in enumerate(handle, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    parsed = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Malformed JSONL row at {path}:{line_no}: {exc}"
                    ) from exc
                if not isinstance(parsed, dict):
                    raise ValueError(
                        f"Expected JSON object at {path}:{line_no}, got {type(parsed).__name__}"
                    )
                rows.append(parsed)
        return rows
    raise ValueError(f"Unsupported dataset file format: {path}")


def _read_corpus_files(paths: Sequence[Path]) -> dict[str, dict[str, str]]:
    corpus: dict[str, dict[str, str]] = {}
    for path in paths:
        for row in _iter_rows(path):
            raw_id = row.get("_id")
            if raw_id is None or str(raw_id) == "":
                raise ValueError(f"Corpus row missing '_id' in {path}")
            doc_id = str(raw_id)
            corpus[doc_id] = {
                "title": _safe_str(row.get("title")),
                "text": _safe_str(row.get("text")),
            }
    return corpus


def _read_queries_files(paths: Sequence[Path]) -> dict[str, str]:
    queries: dict[str, str] = {}
    for path in paths:
        for row in _iter_rows(path):
            raw_id = row.get("_id")
            if raw_id is None or str(raw_id) == "":
                raise ValueError(f"Query row missing '_id' in {path}")
            query_id = str(raw_id)
            queries[query_id] = _safe_str(row.get("text"))
    return queries


def _read_qrels_tsv(path: Path) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        rows = [row for row in reader if row and any(cell.strip() for cell in row)]

    if not rows:
        return qrels

    first_norm = [cell.strip() for cell in rows[0]]
    col_map: dict[str, int] = {name: idx for idx, name in enumerate(first_norm)}

    if {"query-id", "corpus-id", "score"}.issubset(col_map):
        q_idx = col_map["query-id"]
        d_idx = col_map["corpus-id"]
        s_idx = col_map["score"]
        data_rows = rows[1:]
    elif {"query_id", "corpus_id", "score"}.issubset(col_map):
        q_idx = col_map["query_id"]
        d_idx = col_map["corpus_id"]
        s_idx = col_map["score"]
        data_rows = rows[1:]
    else:
        q_idx, d_idx, s_idx = 0, 1, 2
        data_rows = rows

    min_cols = max(q_idx, d_idx, s_idx) + 1
    for row_idx, row in enumerate(data_rows, start=1):
        if len(row) < min_cols:
            raise ValueError(
                f"Malformed qrels row {row_idx} in {path}: expected >= {min_cols} columns, got {len(row)}"
            )
        qid = row[q_idx].strip()
        doc_id = row[d_idx].strip()
        if not qid or not doc_id:
            raise ValueError(f"Empty query or corpus ID in {path} row {row_idx}")
        try:
            score = int(row[s_idx].strip())
        except ValueError as exc:
            raise ValueError(
                f"Invalid integer qrels score {row[s_idx]!r} in {path} row {row_idx}"
            ) from exc
        qrels.setdefault(qid, {})[doc_id] = score

    return qrels


def _discover_hf_data_files(repo_files: Sequence[str], kind: str, repo_id: str) -> list[str]:
    parquet_shards = sorted(
        f for f in repo_files if f.startswith(f"{kind}/") and f.endswith(".parquet")
    )
    if parquet_shards:
        return parquet_shards

    single_parquet = f"{kind}.parquet"
    if single_parquet in repo_files:
        return [single_parquet]

    jsonl_shards = sorted(
        f for f in repo_files if f.startswith(f"{kind}/") and f.endswith(".jsonl")
    )
    if jsonl_shards:
        return jsonl_shards

    single_jsonl = f"{kind}.jsonl"
    if single_jsonl in repo_files:
        return [single_jsonl]

    raise FileNotFoundError(
        f"No {kind} parquet or jsonl files found in Hugging Face dataset repo {repo_id!r}"
    )


def _is_hf_offline() -> bool:
    if "HF_HUB_OFFLINE" in os.environ:
        return os.environ["HF_HUB_OFFLINE"].strip().lower() in {"1", "true", "yes", "on"}
    return bool(constants.HF_HUB_OFFLINE)


def _snapshot_files(repo_id: str, revision: str | None) -> tuple[list[str], Path]:
    snap = Path(
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            revision=revision,
            local_files_only=True,
        )
    )
    repo_files = sorted(
        p.relative_to(snap).as_posix()
        for p in snap.rglob("*")
        if p.is_file() or p.is_symlink()
    )
    return repo_files, snap


def _list_hf_repo_files(repo_id: str, revision: str | None) -> tuple[list[str], Path | None]:
    if _is_hf_offline():
        return _snapshot_files(repo_id, revision)

    api = HfApi()
    try:
        repo_files = api.list_repo_files(
            repo_id=repo_id,
            repo_type="dataset",
            revision=revision,
        )
        return list(repo_files), None
    except OfflineModeIsEnabled:
        return _snapshot_files(repo_id, revision)
    except OSError as exc:
        if isinstance(exc, HfHubHTTPError):
            raise
        try:
            return _snapshot_files(repo_id, revision)
        except LocalEntryNotFoundError:
            raise exc from None


def _resolve_hf_files(
    repo_id: str,
    filenames: Sequence[str],
    revision: str | None,
    snapshot_root: Path | None,
) -> list[Path]:
    if snapshot_root is not None:
        return [snapshot_root / filename for filename in filenames]
    return [
        Path(
            hf_hub_download(
                repo_id,
                filename,
                repo_type="dataset",
                revision=revision,
            )
        )
        for filename in filenames
    ]


def _load_hf_beir(config: BeIRDatasetConfig) -> BeIRDataset:
    corpus_repo_files, corpus_snap = _list_hf_repo_files(
        config.corpus_repo, config.corpus_revision
    )
    corpus_filenames = _discover_hf_data_files(corpus_repo_files, "corpus", config.corpus_repo)
    queries_filenames = _discover_hf_data_files(corpus_repo_files, "queries", config.corpus_repo)

    qrels_repo_files, qrels_snap = _list_hf_repo_files(
        config.qrels_repo, config.qrels_revision
    )
    qrels_candidates = (f"{config.split}.tsv", f"qrels/{config.split}.tsv")
    qrels_filename = next((cand for cand in qrels_candidates if cand in qrels_repo_files), None)
    if qrels_filename is None:
        available = sorted({Path(f).stem for f in qrels_repo_files if f.endswith(".tsv")})
        raise ValueError(
            f"Split {config.split!r} not available in {config.qrels_repo}; available splits: {available}"
        )

    corpus_paths = _resolve_hf_files(
        config.corpus_repo, corpus_filenames, config.corpus_revision, corpus_snap
    )
    queries_paths = _resolve_hf_files(
        config.corpus_repo, queries_filenames, config.corpus_revision, corpus_snap
    )
    [qrels_path] = _resolve_hf_files(
        config.qrels_repo, [qrels_filename], config.qrels_revision, qrels_snap
    )

    return BeIRDataset(
        name=config.name,
        split=config.split,
        corpus=_read_corpus_files(corpus_paths),
        queries=_read_queries_files(queries_paths),
        qrels=_read_qrels_tsv(qrels_path),
    )


def _discover_local_data_files(root: Path, kind: str) -> list[Path]:
    single_parquet = root / f"{kind}.parquet"
    if single_parquet.is_file():
        return [single_parquet]

    kind_dir = root / kind
    if kind_dir.is_dir():
        parquet_shards = sorted(p for p in kind_dir.glob("*.parquet") if p.is_file())
        if parquet_shards:
            return parquet_shards

    single_jsonl = root / f"{kind}.jsonl"
    if single_jsonl.is_file():
        return [single_jsonl]

    if kind_dir.is_dir():
        jsonl_shards = sorted(p for p in kind_dir.glob("*.jsonl") if p.is_file())
        if jsonl_shards:
            return jsonl_shards

    raise FileNotFoundError(f"No local {kind} (.parquet or .jsonl) found in {root}")


def _load_local_beir(config: BeIRDatasetConfig) -> BeIRDataset:
    assert config.local_dir is not None
    root = Path(config.local_dir)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Local BeIR directory not found: {root}")

    corpus_paths = _discover_local_data_files(root, "corpus")
    queries_paths = _discover_local_data_files(root, "queries")

    qrels_candidates = (
        root / "qrels" / f"{config.split}.tsv",
        root / f"{config.split}.tsv",
    )
    qrels_path = next((p for p in qrels_candidates if p.is_file()), None)
    if qrels_path is None:
        qrels_dir = root / "qrels"
        existing_tsvs: list[Path] = []
        if qrels_dir.is_dir():
            existing_tsvs.extend(p for p in qrels_dir.glob("*.tsv") if p.is_file())
        existing_tsvs.extend(p for p in root.glob("*.tsv") if p.is_file())

        if existing_tsvs or qrels_dir.is_dir():
            available = sorted({p.stem for p in existing_tsvs})
            raise ValueError(
                f"Split {config.split!r} not available in {root}; available splits: {available}"
            )
        raise FileNotFoundError(
            f"No qrels TSV files found for split {config.split!r} in {root}"
        )

    return BeIRDataset(
        name=config.name,
        split=config.split,
        corpus=_read_corpus_files(corpus_paths),
        queries=_read_queries_files(queries_paths),
        qrels=_read_qrels_tsv(qrels_path),
    )


def load_beir_dataset(config: BeIRDatasetConfig | None = None) -> BeIRDataset:
    """Load a BeIR dataset from a local directory or Hugging Face repositories."""
    resolved = BeIRDatasetConfig() if config is None else config
    if resolved.local_dir is not None:
        return _load_local_beir(resolved)
    return _load_hf_beir(resolved)
