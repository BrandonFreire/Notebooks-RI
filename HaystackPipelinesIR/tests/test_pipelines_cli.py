"""Unit and integration tests for src.cli, scripts/* runners, and examen_haystack.ipynb."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.artifacts import (
    DOCUMENT_STORE_FILENAME,
    INDEX_ARTIFACT_FILENAME,
    PREPROCESSED_DOCS_FILENAME,
    load_indexing_artifacts,
    load_preprocessed_documents,
    load_results,
)
from src.cli import main as cli_main
from src.config import BeIRDatasetConfig, PipelineConfig

REPO_ROOT = Path(__file__).resolve().parents[1]


def _offline_env() -> dict[str, str]:
    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    return env


def _write_local_beir_dataset(root: Path, split: str = "test") -> Path:
    """Create a tiny self-contained BeIR Parquet+TSV dataset for offline CLI/script tests."""
    corpus_rows = [
        {"_id": "D1", "title": "Statins", "text": "Statins lower cholesterol and breast cancer risk."},
        {"_id": "D2", "title": "Fiber", "text": "Dietary fiber improves gut health and cholesterol."},
        {"_id": "D3", "title": "Vitamin D", "text": "Vitamin D supports bone mineral density."},
        {"_id": "D4", "title": "Oncology", "text": "Breast cancer screening reduces mortality."},
    ]
    query_rows = [
        {"_id": "Q1", "title": "", "text": "statins breast cancer"},
        {"_id": "Q2", "title": "", "text": "dietary fiber cholesterol"},
    ]
    (root / "corpus").mkdir(parents=True, exist_ok=True)
    (root / "queries").mkdir(parents=True, exist_ok=True)
    (root / "qrels").mkdir(parents=True, exist_ok=True)

    pq.write_table(pa.Table.from_pylist(corpus_rows), root / "corpus" / "corpus-00000-of-00001.parquet")
    pq.write_table(pa.Table.from_pylist(query_rows), root / "queries" / "queries-00000-of-00001.parquet")
    (root / "qrels" / f"{split}.tsv").write_text(
        "query-id\tcorpus-id\tscore\n"
        "Q1\tD1\t2\n"
        "Q1\tD4\t1\n"
        "Q2\tD2\t2\n"
        "Q2\tD1\t1\n",
        encoding="utf-8",
    )
    return root


def _write_config(
    path: Path,
    local_dir: Path,
    work_dir: Path,
    *,
    name: str = "tiny-beir",
    split: str = "test",
    stem: bool = True,
    top_k: int = 10,
) -> Path:
    cfg = PipelineConfig(
        dataset=BeIRDatasetConfig(
            name=name,
            corpus_repo="local/corpus",
            qrels_repo="local/qrels",
            split=split,
            corpus_revision=None,
            qrels_revision=None,
            local_dir=str(local_dir),
        ),
        stem=stem,
        top_k=top_k,
        work_dir=str(work_dir),
    )
    return cfg.to_json(path)


# ---------------------------------------------------------------------------
# src.cli unit & integration tests
# ---------------------------------------------------------------------------


def test_cli_help_lists_subcommands(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        cli_main(["--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    for subcmd in ("preprocess", "index", "retrieve", "run-all"):
        assert subcmd in out


def test_cli_staged_execution_and_overrides(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    beir_dir = _write_local_beir_dataset(tmp_path / "beir", split="test")
    cfg_work = tmp_path / "cfg_work"
    override_work = tmp_path / "override_work"
    cfg_path = _write_config(tmp_path / "cfg.json", beir_dir, cfg_work, stem=True, top_k=10)

    # Override --no-stem and --work-dir on preprocess
    rc_pre = cli_main(
        [
            "preprocess",
            "--config",
            str(cfg_path),
            "--work-dir",
            str(override_work),
            "--no-stem",
        ]
    )
    assert rc_pre == 0
    pre_file = override_work / PREPROCESSED_DOCS_FILENAME
    assert pre_file.is_file()
    docs = load_preprocessed_documents(pre_file)
    assert len(docs) == 4
    assert all(doc.meta["stem"] is False for doc in docs)

    # Index reads preprocessed_docs.json and infers stem=False
    rc_idx = cli_main(["index", "--config", str(cfg_path), "--work-dir", str(override_work)])
    assert rc_idx == 0
    assert (override_work / DOCUMENT_STORE_FILENAME).is_file()
    assert (override_work / INDEX_ARTIFACT_FILENAME).is_file()
    store, artifact = load_indexing_artifacts(override_work)
    assert artifact.N == 4
    assert artifact.stem is False
    assert store.count_documents() == 4

    # Retrieve all models with --top-k override
    rc_ret = cli_main(
        [
            "retrieve",
            "--config",
            str(cfg_path),
            "--work-dir",
            str(override_work),
            "--model",
            "all",
            "--top-k",
            "3",
        ]
    )
    assert rc_ret == 0
    out = capsys.readouterr().out
    assert "BM25" in out.upper()
    for model in ("jaccard", "tfidf", "bm25"):
        res = load_results(override_work / f"results_{model}.json")
        assert res["model"] == model
        assert res["top_k"] == 3
        assert set(res["summary"].keys()) == {"P@10", "R@10", "NDCG@10"}

    combined = load_results(override_work / "results.json")
    assert combined["model"] == "all"
    assert set(combined["models"].keys()) == {"jaccard", "tfidf", "bm25"}


def test_cli_single_query_mode_for_retrieve_and_run_all(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    beir_dir = _write_local_beir_dataset(tmp_path / "beir", split="test")
    work_dir = tmp_path / "work"
    cfg_path = _write_config(tmp_path / "cfg.json", beir_dir, work_dir, stem=True, top_k=5)

    rc = cli_main(
        [
            "run-all",
            "--config",
            str(cfg_path),
            "--model",
            "bm25",
            "--top-k",
            "2",
            "--query",
            "statins cholesterol",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "D1" in out
    payload = load_results(work_dir / "results_bm25.json")
    assert payload["model"] == "bm25"
    assert payload["top_k"] == 2
    assert len(payload["documents"]) == 2
    assert payload["documents"][0]["id"] == "D1"

    # Also test retrieve --query --model all
    rc_all = cli_main(
        [
            "retrieve",
            "--config",
            str(cfg_path),
            "--model",
            "all",
            "--top-k",
            "2",
            "--query",
            "dietary fiber",
        ]
    )
    assert rc_all == 0
    for model in ("jaccard", "tfidf", "bm25"):
        assert (work_dir / f"results_{model}.json").is_file()
    combined = load_results(work_dir / "results.json")
    assert combined["model"] == "all"
    assert combined["query"] == "dietary fiber"


def test_cli_corpus_swap_via_json_config(tmp_path: Path) -> None:
    beir_a = _write_local_beir_dataset(tmp_path / "corpus_a", split="test")
    beir_b = _write_local_beir_dataset(tmp_path / "corpus_b", split="dev")

    cfg_a = _write_config(tmp_path / "a.json", beir_a, tmp_path / "work_a", name="corpus-a", split="test")
    cfg_b = _write_config(tmp_path / "b.json", beir_b, tmp_path / "work_b", name="corpus-b", split="dev")

    assert cli_main(["run-all", "--config", str(cfg_a), "--model", "all"]) == 0
    assert cli_main(["run-all", "--config", str(cfg_b), "--model", "all"]) == 0

    res_a = load_results(tmp_path / "work_a" / "results.json")
    res_b = load_results(tmp_path / "work_b" / "results.json")
    assert res_a["dataset"] == "corpus-a" and res_a["split"] == "test"
    assert res_b["dataset"] == "corpus-b" and res_b["split"] == "dev"


def test_cli_error_paths_return_nonzero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # 1. Missing config file
    assert cli_main(["preprocess", "--config", str(tmp_path / "missing.json")]) != 0
    assert "Error:" in capsys.readouterr().err

    beir_dir = _write_local_beir_dataset(tmp_path / "beir", split="test")
    work_dir = tmp_path / "work"
    cfg_path = _write_config(tmp_path / "cfg.json", beir_dir, work_dir, stem=True)

    # 2. Index without preprocessed_docs.json
    assert cli_main(["index", "--config", str(cfg_path)]) != 0
    assert "Error:" in capsys.readouterr().err

    # 3. Retrieve without index artifacts
    assert cli_main(["retrieve", "--config", str(cfg_path), "--model", "bm25"]) != 0
    assert "Error:" in capsys.readouterr().err

    # 4. Invalid model choice triggers argparse SystemExit(2)
    with pytest.raises(SystemExit) as exc:
        cli_main(["retrieve", "--config", str(cfg_path), "--model", "invalid_model"])
    assert exc.value.code != 0

    # 5. Invalid --top-k <= 0
    assert cli_main(["run-all", "--config", str(cfg_path), "--top-k", "0"]) != 0
    assert "Error:" in capsys.readouterr().err

    # 6. Stemming mismatch between indexed artifact (stem=True) and retrieve --no-stem
    assert cli_main(["preprocess", "--config", str(cfg_path)]) == 0
    assert cli_main(["index", "--config", str(cfg_path)]) == 0
    assert cli_main(["retrieve", "--config", str(cfg_path), "--no-stem"]) != 0
    assert "mismatch" in capsys.readouterr().err.lower()


# ---------------------------------------------------------------------------
# Standalone scripts/* subprocess tests
# ---------------------------------------------------------------------------


def test_standalone_scripts_execution(tmp_path: Path) -> None:
    beir_dir = _write_local_beir_dataset(tmp_path / "beir", split="test")
    staged_work = tmp_path / "staged_work"
    all_work = tmp_path / "all_work"
    cfg_path = _write_config(tmp_path / "cfg.json", beir_dir, staged_work, stem=True, top_k=5)
    env = _offline_env()

    for script_name, extra_args in [
        ("run_preprocessing.py", ["--work-dir", str(staged_work)]),
        ("run_indexing.py", ["--work-dir", str(staged_work)]),
        ("run_retrieval.py", ["--work-dir", str(staged_work), "--model", "bm25"]),
    ]:
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / script_name), "--config", str(cfg_path), *extra_args],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"{script_name} failed: {proc.stderr}"

    assert (staged_work / PREPROCESSED_DOCS_FILENAME).is_file()
    assert (staged_work / DOCUMENT_STORE_FILENAME).is_file()
    assert (staged_work / INDEX_ARTIFACT_FILENAME).is_file()
    assert (staged_work / "results_bm25.json").is_file()

    proc_all = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run_all.py"),
            "--config",
            str(cfg_path),
            "--work-dir",
            str(all_work),
            "--model",
            "all",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_all.returncode == 0, proc_all.stderr
    for model in ("jaccard", "tfidf", "bm25"):
        assert (all_work / f"results_{model}.json").is_file()


# ---------------------------------------------------------------------------
# Notebook sanity test
# ---------------------------------------------------------------------------


def test_notebook_executed_cleanly_without_errors() -> None:
    nb_path = REPO_ROOT / "examen_haystack.ipynb"
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb.get("nbformat", 0) >= 4
    code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
    assert len(code_cells) >= 4
    assert all(c.get("outputs") for c in code_cells)
    for cell in code_cells:
        for output in cell.get("outputs", []):
            assert output.get("output_type") != "error", f"Notebook error output: {output}"
