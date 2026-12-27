"""Configuration dataclasses and JSON serialization for BeIR datasets and Haystack pipelines."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class BeIRDatasetConfig:
    """Configuration for loading a BeIR dataset from Hugging Face or a local directory."""

    name: str = "nfcorpus"
    corpus_repo: str = "BeIR/nfcorpus"
    qrels_repo: str = "BeIR/nfcorpus-qrels"
    split: str = "test"
    corpus_revision: str | None = "b5026a0e96e8a7ac4f95f482a596389289d46269"
    qrels_revision: str | None = "a451b3b26d3ae1358f259c1a3a4dd61fcea35a65"
    local_dir: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("BeIRDatasetConfig.name must be a non-empty string.")
        if (
            not isinstance(self.split, str)
            or not self.split.strip()
            or self.split != self.split.strip()
            or "/" in self.split
            or "\\" in self.split
            or ".." in self.split
        ):
            raise ValueError(f"Invalid dataset split name: {self.split!r}")
        if self.local_dir is None:
            if not isinstance(self.corpus_repo, str) or not self.corpus_repo.strip():
                raise ValueError(
                    "BeIRDatasetConfig.corpus_repo must be non-empty when local_dir is None."
                )
            if not isinstance(self.qrels_repo, str) or not self.qrels_repo.strip():
                raise ValueError(
                    "BeIRDatasetConfig.qrels_repo must be non-empty when local_dir is None."
                )
        elif not isinstance(self.local_dir, str) or not self.local_dir.strip():
            raise ValueError(
                "BeIRDatasetConfig.local_dir must be a non-empty string when provided."
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BeIRDatasetConfig:
        if not isinstance(data, Mapping):
            raise TypeError(f"Expected Mapping for BeIRDatasetConfig, got {type(data).__name__}")
        return cls(**dict(data))


@dataclass(frozen=True)
class PipelineConfig:
    """Top-level configuration shared across Preprocessing, Indexing, and Retrieval pipelines."""

    dataset: BeIRDatasetConfig = field(default_factory=BeIRDatasetConfig)
    stem: bool = True
    top_k: int = 10
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    work_dir: str = ".pipeline_artifacts"

    def __post_init__(self) -> None:
        if not isinstance(self.dataset, BeIRDatasetConfig):
            raise TypeError(
                f"PipelineConfig.dataset must be BeIRDatasetConfig, got {type(self.dataset).__name__}"
            )
        if not isinstance(self.stem, bool):
            raise TypeError(f"PipelineConfig.stem must be bool, got {type(self.stem).__name__}")
        if not isinstance(self.top_k, int) or isinstance(self.top_k, bool) or self.top_k <= 0:
            raise ValueError(f"PipelineConfig.top_k must be a positive int, got {self.top_k!r}")
        if (
            isinstance(self.bm25_k1, bool)
            or not isinstance(self.bm25_k1, (int, float))
            or not math.isfinite(self.bm25_k1)
            or self.bm25_k1 < 0
        ):
            raise ValueError(
                f"PipelineConfig.bm25_k1 must be a finite number >= 0, got {self.bm25_k1!r}"
            )
        if (
            isinstance(self.bm25_b, bool)
            or not isinstance(self.bm25_b, (int, float))
            or not math.isfinite(self.bm25_b)
            or not (0.0 <= self.bm25_b <= 1.0)
        ):
            raise ValueError(
                f"PipelineConfig.bm25_b must be a finite number in [0.0, 1.0], got {self.bm25_b!r}"
            )
        if not isinstance(self.work_dir, str) or not self.work_dir.strip():
            raise ValueError("PipelineConfig.work_dir must be a non-empty string.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PipelineConfig:
        if not isinstance(data, Mapping):
            raise TypeError(f"Expected Mapping for PipelineConfig, got {type(data).__name__}")
        payload = dict(data)
        if "dataset" in payload:
            ds_raw = payload["dataset"]
            if isinstance(ds_raw, BeIRDatasetConfig):
                pass
            elif isinstance(ds_raw, Mapping):
                payload["dataset"] = BeIRDatasetConfig.from_dict(ds_raw)
            else:
                raise TypeError(
                    f"PipelineConfig.dataset must be a mapping or BeIRDatasetConfig, got {type(ds_raw).__name__}"
                )
        return cls(**payload)

    def to_json(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return out_path

    @classmethod
    def from_json(cls, path: str | Path) -> PipelineConfig:
        src_path = Path(path)
        if not src_path.exists():
            raise FileNotFoundError(f"Config file not found: {src_path}")
        payload = json.loads(src_path.read_text(encoding="utf-8"))
        return cls.from_dict(payload)
