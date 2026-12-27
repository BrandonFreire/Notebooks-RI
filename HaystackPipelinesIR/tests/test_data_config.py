"""Unit and integration tests for BeIR configuration and data loading."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.config import BeIRDatasetConfig, PipelineConfig
from src.data import BeIRDataset, load_beir_dataset


def _write_parquet(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, path)


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = "\n".join(json.dumps(row) for row in rows) + "\n"
    path.write_text(content, encoding="utf-8")


# ---------------------------------------------------------------------------
# Configuration tests
# ---------------------------------------------------------------------------


def test_config_defaults_and_frozen() -> None:
    cfg = PipelineConfig()
    assert cfg.dataset.name == "nfcorpus"
    assert cfg.dataset.corpus_repo == "BeIR/nfcorpus"
    assert cfg.dataset.qrels_repo == "BeIR/nfcorpus-qrels"
    assert cfg.dataset.split == "test"
    assert cfg.dataset.local_dir is None
    assert cfg.stem is True
    assert cfg.top_k == 10
    assert cfg.bm25_k1 == 1.5
    assert cfg.bm25_b == 0.75
    assert cfg.work_dir == ".pipeline_artifacts"

    with pytest.raises(Exception):
        cfg.top_k = 20  # type: ignore[misc]


def test_config_validation_errors() -> None:
    with pytest.raises(ValueError):
        BeIRDatasetConfig(name="   ")
    with pytest.raises(ValueError):
        BeIRDatasetConfig(split="")
    with pytest.raises(ValueError):
        BeIRDatasetConfig(split=" test ")
    with pytest.raises(ValueError):
        BeIRDatasetConfig(split="test\n")
    with pytest.raises(ValueError):
        BeIRDatasetConfig(split="../test")
    with pytest.raises(ValueError):
        BeIRDatasetConfig(split="a/b")
    with pytest.raises(ValueError):
        BeIRDatasetConfig(corpus_repo="", local_dir=None)
    with pytest.raises(ValueError):
        BeIRDatasetConfig(qrels_repo="", local_dir=None)
    with pytest.raises(ValueError):
        BeIRDatasetConfig(local_dir="   ")

    with pytest.raises(ValueError):
        PipelineConfig(top_k=0)
    with pytest.raises(ValueError):
        PipelineConfig(top_k=-5)
    with pytest.raises(ValueError):
        PipelineConfig(bm25_k1=-0.1)
    with pytest.raises(ValueError):
        PipelineConfig(bm25_k1=float("nan"))
    with pytest.raises(ValueError):
        PipelineConfig(bm25_k1=float("inf"))
    with pytest.raises(ValueError):
        PipelineConfig(bm25_k1=float("-inf"))
    with pytest.raises(ValueError):
        PipelineConfig(bm25_b=-0.01)
    with pytest.raises(ValueError):
        PipelineConfig(bm25_b=1.01)
    with pytest.raises(ValueError):
        PipelineConfig(bm25_b=float("nan"))
    with pytest.raises(ValueError):
        PipelineConfig(bm25_b=float("inf"))
    with pytest.raises(ValueError):
        PipelineConfig(work_dir="")
    with pytest.raises(FileNotFoundError):
        PipelineConfig.from_json("configs/does_not_exist.json")
    with pytest.raises(TypeError):
        PipelineConfig.from_dict({"dataset": "invalid"})


def test_config_json_roundtrip(tmp_path: Path) -> None:
    custom = PipelineConfig(
        dataset=BeIRDatasetConfig(
            name="custom-beir",
            corpus_repo="org/corpus",
            qrels_repo="org/qrels",
            split="dev",
            corpus_revision="rev1",
            qrels_revision="rev2",
            local_dir=str(tmp_path / "beir"),
        ),
        stem=False,
        top_k=25,
        bm25_k1=1.2,
        bm25_b=0.6,
        work_dir="custom_artifacts",
    )
    out_file = tmp_path / "nested" / "pipeline.json"
    saved = custom.to_json(out_file)
    assert saved == out_file
    loaded = PipelineConfig.from_json(out_file)
    assert loaded == custom


def test_repo_configs_nfcorpus_and_scifact() -> None:
    nf = PipelineConfig.from_json(Path("configs/nfcorpus.json"))
    assert nf.dataset.name == "nfcorpus"
    assert nf.dataset.corpus_repo == "BeIR/nfcorpus"
    assert nf.dataset.qrels_repo == "BeIR/nfcorpus-qrels"
    assert nf.dataset.split == "test"
    assert nf.dataset.corpus_revision == "b5026a0e96e8a7ac4f95f482a596389289d46269"
    assert nf.dataset.qrels_revision == "a451b3b26d3ae1358f259c1a3a4dd61fcea35a65"
    assert nf.stem is True
    assert nf.top_k == 10

    sf = PipelineConfig.from_json(Path("configs/scifact.json"))
    assert sf.dataset.name == "scifact"
    assert sf.dataset.corpus_repo == "BeIR/scifact"
    assert sf.dataset.qrels_repo == "BeIR/scifact-qrels"
    assert sf.dataset.split == "test"
    assert sf.dataset.corpus_revision == "b3b5335604bf5ee3c4447671af975ea25143d4f5"
    assert sf.dataset.qrels_revision == "2938d17dc3b09882fdb8c12bbbe2e2dc0e75a029"
    assert sf.stem is True
    assert sf.top_k == 10


# ---------------------------------------------------------------------------
# Local BeIR fixture tests (offline)
# ---------------------------------------------------------------------------


def test_load_local_multishard_parquet_with_nulls_and_string_ids(tmp_path: Path) -> None:
    root = tmp_path / "beir_parquet"
    _write_parquet(
        root / "corpus" / "corpus-00000-of-00002.parquet",
        [
            {"_id": "007", "title": None, "text": "Agent report"},
            {"_id": "DOC-A", "title": "Alpha", "text": None},
        ],
    )
    _write_parquet(
        root / "corpus" / "corpus-00001-of-00002.parquet",
        [
            {"_id": "DOC-B", "title": "Beta", "text": "Second shard text"},
        ],
    )
    _write_parquet(
        root / "queries" / "queries-00000-of-00002.parquet",
        [{"_id": "01", "title": "", "text": "alpha query"}],
    )
    _write_parquet(
        root / "queries" / "queries-00001-of-00002.parquet",
        [{"_id": "Q-2", "title": "", "text": None}],
    )
    qrels_path = root / "qrels" / "test.tsv"
    qrels_path.parent.mkdir(parents=True, exist_ok=True)
    qrels_path.write_text(
        "query-id\tcorpus-id\tscore\n01\t007\t2\n01\tDOC-B\t1\n",
        encoding="utf-8",
    )

    cfg = BeIRDatasetConfig(name="local-pq", split="test", local_dir=str(root))
    ds = load_beir_dataset(cfg)

    assert isinstance(ds, BeIRDataset)
    assert ds.name == "local-pq"
    assert ds.split == "test"
    assert set(ds.corpus.keys()) == {"007", "DOC-A", "DOC-B"}
    assert all(isinstance(k, str) for k in ds.corpus)
    assert ds.corpus["007"] == {"title": "", "text": "Agent report"}
    assert ds.corpus["DOC-A"] == {"title": "Alpha", "text": ""}
    assert ds.corpus["DOC-B"] == {"title": "Beta", "text": "Second shard text"}
    assert ds.queries == {"01": "alpha query", "Q-2": ""}
    assert ds.qrels == {"01": {"007": 2, "DOC-B": 1}}


def test_load_local_jsonl_and_headerless_tsv(tmp_path: Path) -> None:
    root = tmp_path / "beir_jsonl"
    _write_jsonl(
        root / "corpus.jsonl",
        [
            {"_id": "d1", "title": "Doc 1", "text": "Body one"},
            {"_id": "d2", "title": None, "text": "Body two"},
        ],
    )
    _write_jsonl(
        root / "queries.jsonl",
        [{"_id": "q1", "text": "body one"}],
    )
    # Include UTF-8 BOM and no header row
    (root / "test.tsv").write_text("\ufeffq1\td1\t2\nq1\td2\t0\n", encoding="utf-8")

    cfg = BeIRDatasetConfig(name="local-jsonl", split="test", local_dir=str(root))
    ds = load_beir_dataset(cfg)

    assert ds.corpus == {
        "d1": {"title": "Doc 1", "text": "Body one"},
        "d2": {"title": "", "text": "Body two"},
    }
    assert ds.queries == {"q1": "body one"}
    assert ds.qrels == {"q1": {"d1": 2, "d2": 0}}


def test_load_local_error_handling(tmp_path: Path) -> None:
    missing_dir_cfg = BeIRDatasetConfig(name="missing", split="test", local_dir=str(tmp_path / "nope"))
    with pytest.raises(FileNotFoundError):
        load_beir_dataset(missing_dir_cfg)

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError):
        load_beir_dataset(BeIRDatasetConfig(name="empty", split="test", local_dir=str(empty_dir)))

    partial_dir = tmp_path / "partial"
    _write_jsonl(partial_dir / "corpus.jsonl", [{"_id": "d1", "title": "", "text": "x"}])
    with pytest.raises(FileNotFoundError):
        load_beir_dataset(BeIRDatasetConfig(name="partial", split="test", local_dir=str(partial_dir)))

    _write_jsonl(partial_dir / "queries.jsonl", [{"_id": "q1", "text": "x"}])
    with pytest.raises(FileNotFoundError):
        load_beir_dataset(BeIRDatasetConfig(name="partial", split="test", local_dir=str(partial_dir)))

    # Add a valid train.tsv so requesting missing 'dev' raises ValueError
    (partial_dir / "qrels").mkdir()
    (partial_dir / "qrels" / "train.tsv").write_text(
        "query-id\tcorpus-id\tscore\nq1\td1\t1\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="available splits"):
        load_beir_dataset(BeIRDatasetConfig(name="partial", split="dev", local_dir=str(partial_dir)))

    # Malformed qrels score -> ValueError
    (partial_dir / "qrels" / "bad.tsv").write_text("q1\td1\tnotanint\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid integer qrels score"):
        load_beir_dataset(BeIRDatasetConfig(name="partial", split="bad", local_dir=str(partial_dir)))


# ---------------------------------------------------------------------------
# Mocked Hugging Face multi-shard test (offline)
# ---------------------------------------------------------------------------


def test_hf_multishard_sorted_concatenation_monkeypatched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import src.data as data_mod

    shard_1 = tmp_path / "corpus-00001-of-00002.parquet"
    shard_0 = tmp_path / "corpus-00000-of-00002.parquet"
    queries_0 = tmp_path / "queries-00000-of-00001.parquet"
    qrels_file = tmp_path / "eval.tsv"

    # Intentionally write duplicate key across shards to verify sorted shard order (0 then 1)
    _write_parquet(
        shard_0,
        [
            {"_id": "doc-1", "title": "First", "text": "from shard 0"},
            {"_id": "doc-dup", "title": "Old", "text": "from shard 0"},
        ],
    )
    _write_parquet(
        shard_1,
        [
            {"_id": "doc-2", "title": "Second", "text": "from shard 1"},
            {"_id": "doc-dup", "title": "New", "text": "from shard 1"},
        ],
    )
    _write_parquet(queries_0, [{"_id": "q-1", "title": "", "text": "find doc"}])
    qrels_file.write_text("query-id\tcorpus-id\tscore\nq-1\tdoc-2\t1\n", encoding="utf-8")

    file_map = {
        ("mock/corpus", "corpus/corpus-00000-of-00002.parquet"): str(shard_0),
        ("mock/corpus", "corpus/corpus-00001-of-00002.parquet"): str(shard_1),
        ("mock/corpus", "queries/queries-00000-of-00001.parquet"): str(queries_0),
        ("mock/qrels", "qrels/eval.tsv"): str(qrels_file),
    }
    download_calls: list[str] = []

    class FakeHfApi:
        def list_repo_files(self, repo_id: str, repo_type: str = "dataset", revision: str | None = None):
            if repo_id == "mock/corpus":
                # Deliberately unsorted order
                return [
                    "README.md",
                    "corpus/corpus-00001-of-00002.parquet",
                    "queries/queries-00000-of-00001.parquet",
                    "corpus/corpus-00000-of-00002.parquet",
                ]
            if repo_id == "mock/qrels":
                return ["qrels/eval.tsv"]
            raise AssertionError(f"Unexpected repo_id: {repo_id}")

    def fake_hf_hub_download(
        repo_id: str, filename: str, repo_type: str = "dataset", revision: str | None = None
    ) -> str:
        download_calls.append(filename)
        return file_map[(repo_id, filename)]

    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setattr(data_mod.constants, "HF_HUB_OFFLINE", False)
    monkeypatch.setattr(data_mod, "HfApi", FakeHfApi)
    monkeypatch.setattr(data_mod, "hf_hub_download", fake_hf_hub_download)

    cfg = BeIRDatasetConfig(
        name="mock-multishard",
        corpus_repo="mock/corpus",
        qrels_repo="mock/qrels",
        split="eval",
        corpus_revision=None,
        qrels_revision=None,
    )
    ds = load_beir_dataset(cfg)

    assert download_calls[:2] == [
        "corpus/corpus-00000-of-00002.parquet",
        "corpus/corpus-00001-of-00002.parquet",
    ]
    assert set(ds.corpus.keys()) == {"doc-1", "doc-2", "doc-dup"}
    assert ds.corpus["doc-dup"]["title"] == "New"
    assert ds.queries == {"q-1": "find doc"}
    assert ds.qrels == {"q-1": {"doc-2": 1}}


def test_hf_offline_fallback_on_offline_mode_error_monkeypatched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from huggingface_hub.errors import OfflineModeIsEnabled

    import src.data as data_mod

    corpus_snap = tmp_path / "corpus_snap"
    qrels_snap = tmp_path / "qrels_snap"
    _write_parquet(
        corpus_snap / "corpus" / "corpus-00000-of-00001.parquet",
        [{"_id": "d-10", "title": "Cached Title", "text": "Cached Body"}],
    )
    _write_parquet(
        corpus_snap / "queries" / "queries-00000-of-00001.parquet",
        [{"_id": "q-10", "title": "", "text": "cached query"}],
    )
    qrels_snap.mkdir(parents=True, exist_ok=True)
    (qrels_snap / "test.tsv").write_text(
        "query-id\tcorpus-id\tscore\nq-10\td-10\t2\n", encoding="utf-8"
    )

    class OfflineHfApi:
        def list_repo_files(
            self, repo_id: str, repo_type: str = "dataset", revision: str | None = None
        ):
            raise OfflineModeIsEnabled(f"Offline mode blocked {repo_id}")

    def fake_snapshot_download(
        repo_id: str,
        repo_type: str = "dataset",
        revision: str | None = None,
        local_files_only: bool = False,
    ) -> str:
        assert local_files_only is True
        if repo_id == "mock/corpus":
            return str(corpus_snap)
        if repo_id == "mock/qrels":
            return str(qrels_snap)
        raise AssertionError(f"Unexpected repo_id: {repo_id}")

    def fail_download(*args, **kwargs):
        raise AssertionError("hf_hub_download must not be called during snapshot fallback")

    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setattr(data_mod.constants, "HF_HUB_OFFLINE", False)
    monkeypatch.setattr(data_mod, "HfApi", OfflineHfApi)
    monkeypatch.setattr(data_mod, "snapshot_download", fake_snapshot_download)
    monkeypatch.setattr(data_mod, "hf_hub_download", fail_download)

    cfg = BeIRDatasetConfig(
        name="mock-offline",
        corpus_repo="mock/corpus",
        qrels_repo="mock/qrels",
        split="test",
        corpus_revision="rev-c",
        qrels_revision="rev-q",
    )
    ds = load_beir_dataset(cfg)

    assert ds.corpus == {"d-10": {"title": "Cached Title", "text": "Cached Body"}}
    assert ds.queries == {"q-10": "cached query"}
    assert ds.qrels == {"q-10": {"d-10": 2}}


def test_hf_offline_env_skips_api_and_uses_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import src.data as data_mod

    corpus_snap = tmp_path / "corpus_snap"
    qrels_snap = tmp_path / "qrels_snap"
    _write_parquet(
        corpus_snap / "corpus" / "corpus-00000-of-00001.parquet",
        [{"_id": "d-1", "title": "Off", "text": "Env offline"}],
    )
    _write_parquet(
        corpus_snap / "queries" / "queries-00000-of-00001.parquet",
        [{"_id": "q-1", "title": "", "text": "env query"}],
    )
    qrels_snap.mkdir(parents=True, exist_ok=True)
    (qrels_snap / "test.tsv").write_text("q-1\td-1\t1\n", encoding="utf-8")

    class ForbiddenHfApi:
        def list_repo_files(self, *args, **kwargs):
            raise AssertionError("HfApi.list_repo_files must not be called when HF_HUB_OFFLINE=1")

    def fake_snapshot_download(
        repo_id: str,
        repo_type: str = "dataset",
        revision: str | None = None,
        local_files_only: bool = False,
    ) -> str:
        assert local_files_only is True
        return str(corpus_snap if repo_id == "mock/corpus" else qrels_snap)

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(data_mod, "HfApi", ForbiddenHfApi)
    monkeypatch.setattr(data_mod, "snapshot_download", fake_snapshot_download)

    ds = load_beir_dataset(
        BeIRDatasetConfig(
            name="mock-env-offline",
            corpus_repo="mock/corpus",
            qrels_repo="mock/qrels",
            split="test",
            corpus_revision=None,
            qrels_revision=None,
        )
    )
    assert ds.corpus == {"d-1": {"title": "Off", "text": "Env offline"}}
    assert ds.queries == {"q-1": "env query"}
    assert ds.qrels == {"q-1": {"d-1": 1}}


# ---------------------------------------------------------------------------
# Live Hugging Face BeIR integration tests (NFCorpus + SciFact)
# ---------------------------------------------------------------------------


def test_load_nfcorpus_test_split() -> None:
    cfg = PipelineConfig.from_json(Path("configs/nfcorpus.json")).dataset
    ds = load_beir_dataset(cfg)

    assert ds.name == "nfcorpus"
    assert ds.split == "test"
    assert len(ds.corpus) == 3633
    assert len(ds.queries) == 3237
    assert len(ds.qrels) == 323
    assert "MED-10" in ds.corpus
    assert "PLAIN-3" in ds.queries
    assert all(isinstance(doc_id, str) for doc_id in ds.corpus)
    assert all(isinstance(qid, str) for qid in ds.queries)
    assert all(
        isinstance(qid, str) and all(isinstance(did, str) and isinstance(s, int) for did, s in rels.items())
        for qid, rels in ds.qrels.items()
    )


@pytest.mark.parametrize(("split", "expected_qrels"), [("train", 2590), ("dev", 324)])
def test_load_nfcorpus_train_and_dev_splits(split: str, expected_qrels: int) -> None:
    base = PipelineConfig.from_json(Path("configs/nfcorpus.json")).dataset
    ds = load_beir_dataset(replace(base, split=split))
    assert ds.split == split
    assert len(ds.qrels) == expected_qrels


def test_load_nfcorpus_invalid_split_raises_value_error() -> None:
    base = PipelineConfig.from_json(Path("configs/nfcorpus.json")).dataset
    with pytest.raises(ValueError, match="not available"):
        load_beir_dataset(replace(base, split="nonexistent"))


def test_load_scifact_test_split_and_missing_dev_split() -> None:
    cfg = PipelineConfig.from_json(Path("configs/scifact.json")).dataset
    ds = load_beir_dataset(cfg)

    assert ds.name == "scifact"
    assert ds.split == "test"
    assert len(ds.corpus) == 5183
    assert len(ds.queries) == 1109
    assert len(ds.qrels) == 300
    assert "4983" in ds.corpus
    assert "0" in ds.queries
    assert all(isinstance(doc_id, str) for doc_id in ds.corpus)
    assert all(isinstance(qid, str) for qid in ds.queries)

    with pytest.raises(ValueError, match="not available"):
        load_beir_dataset(replace(cfg, split="dev"))


def test_load_cached_nfcorpus_and_scifact_under_hf_hub_offline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    nf = load_beir_dataset(PipelineConfig.from_json(Path("configs/nfcorpus.json")).dataset)
    assert nf.name == "nfcorpus"
    assert nf.split == "test"
    assert len(nf.corpus) == 3633
    assert len(nf.queries) == 3237
    assert len(nf.qrels) == 323

    sf = load_beir_dataset(PipelineConfig.from_json(Path("configs/scifact.json")).dataset)
    assert sf.name == "scifact"
    assert sf.split == "test"
    assert len(sf.corpus) == 5183
    assert len(sf.queries) == 1109
    assert len(sf.qrels) == 300
