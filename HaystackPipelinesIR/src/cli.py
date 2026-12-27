"""Command-line interface for the three independent Haystack IR pipelines."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from src.artifacts import (
    PREPROCESSED_DOCS_FILENAME,
    load_indexing_artifacts,
    load_preprocessed_documents,
    results_filename,
    save_results,
)
from src.components import SUPPORTED_MODELS
from src.config import PipelineConfig
from src.data import load_beir_dataset
from src.pipelines.indexing import run_indexing_pipeline
from src.pipelines.preprocessing import run_preprocessing_pipeline
from src.pipelines.retrieval import run_end_to_end, run_retrieval_pipeline

MODEL_CHOICES = (*SUPPORTED_MODELS, "all")
DEFAULT_CONFIG_PATH = "configs/nfcorpus.json"


def _build_shared_parent() -> argparse.ArgumentParser:
    parent = argparse.ArgumentParser(add_help=False)
    parent.add_argument(
        "--config",
        default=DEFAULT_CONFIG_PATH,
        help=f"Path to pipeline JSON config (default: {DEFAULT_CONFIG_PATH}).",
    )
    parent.add_argument(
        "--work-dir",
        default=None,
        help="Override artifact/output directory from config.",
    )
    parent.add_argument(
        "--split",
        default=None,
        help="Override dataset split from config (e.g., train, dev, test).",
    )
    parent.add_argument(
        "--stem",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override Porter stemming flag from config (--stem or --no-stem).",
    )
    return parent


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser with preprocess, index, retrieve, and run-all subcommands."""
    shared = _build_shared_parent()
    parser = argparse.ArgumentParser(
        prog="src.cli",
        description="CLI para ejecutar los pipelines Haystack de Preprocesamiento, Indexación y Recuperación.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser(
        "preprocess",
        parents=[shared],
        help="Ejecuta el pipeline de Preprocesamiento y guarda preprocessed_docs.json.",
    )
    subparsers.add_parser(
        "index",
        parents=[shared],
        help="Ejecuta el pipeline de Indexación desde preprocessed_docs.json.",
    )

    retrieve_parser = subparsers.add_parser(
        "retrieve",
        parents=[shared],
        help="Ejecuta el pipeline de Recuperación y evaluación sobre el índice guardado.",
    )
    retrieve_parser.add_argument(
        "--model",
        choices=MODEL_CHOICES,
        default="bm25",
        help="Modelo de recuperación ('jaccard', 'tfidf', 'bm25' o 'all'; por defecto: bm25).",
    )
    retrieve_parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Número de documentos a recuperar por consulta (sobrescribe config.top_k).",
    )
    retrieve_parser.add_argument(
        "--query",
        default=None,
        help="Consulta puntual opcional; si se omite, evalúa el split completo con qrels.",
    )

    run_all_parser = subparsers.add_parser(
        "run-all",
        parents=[shared],
        help="Ejecuta Preprocesamiento -> Indexación -> Recuperación de extremo a extremo.",
    )
    run_all_parser.add_argument(
        "--model",
        choices=MODEL_CHOICES,
        default="all",
        help="Modelo de recuperación ('jaccard', 'tfidf', 'bm25' o 'all'; por defecto: all).",
    )
    run_all_parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Número de documentos a recuperar por consulta (sobrescribe config.top_k).",
    )
    run_all_parser.add_argument(
        "--query",
        default=None,
        help="Consulta puntual opcional; si se omite, evalúa el split completo con qrels.",
    )

    return parser


def _resolve_config(args: argparse.Namespace) -> tuple[PipelineConfig, Path]:
    cfg = PipelineConfig.from_json(args.config)
    dataset_cfg = (
        replace(cfg.dataset, split=args.split)
        if getattr(args, "split", None) is not None
        else cfg.dataset
    )
    stem = cfg.stem if getattr(args, "stem", None) is None else args.stem
    top_k = cfg.top_k if getattr(args, "top_k", None) is None else args.top_k
    work_dir_str = (
        args.work_dir if getattr(args, "work_dir", None) is not None else cfg.work_dir
    )
    effective_cfg = replace(
        cfg,
        dataset=dataset_cfg,
        stem=stem,
        top_k=top_k,
        work_dir=work_dir_str,
    )
    return effective_cfg, Path(work_dir_str)


def _format_metrics_table(rows: list[tuple[str, dict[str, float]]]) -> str:
    lines = ["Model      |   P@10 |   R@10 | NDCG@10", "-----------+--------+--------+--------"]
    for model_name, summary in rows:
        lines.append(
            f"{model_name:<10} | {summary.get('P@10', 0.0):.4f} | "
            f"{summary.get('R@10', 0.0):.4f} | {summary.get('NDCG@10', 0.0):.4f}"
        )
    return "\n".join(lines)


def _print_single_query_hits(model_name: str, payload: dict[str, Any]) -> None:
    docs = payload.get("documents", [])
    print(f"[{model_name}] top {len(docs)} resultados (stem={payload.get('stem')}, top_k={payload.get('top_k')}):")
    for rank, doc in enumerate(docs, start=1):
        score = 0.0 if doc.score is None else float(doc.score)
        title = str((doc.meta or {}).get("title", "")).strip()
        label = f" - {title}" if title else ""
        print(f"  {rank:>2}. {doc.id} (score={score:.4f}){label}")


def _handle_preprocess(cfg: PipelineConfig, work_dir: Path) -> int:
    dataset = load_beir_dataset(cfg.dataset)
    out_path = work_dir / PREPROCESSED_DOCS_FILENAME
    docs = run_preprocessing_pipeline(dataset, stem=cfg.stem, output_path=out_path)
    print(
        f"Preprocesamiento completado: dataset={dataset.name} split={dataset.split} "
        f"docs={len(docs)} stem={cfg.stem} -> {out_path}"
    )
    return 0


def _handle_index(args: argparse.Namespace, work_dir: Path) -> int:
    pre_path = work_dir / PREPROCESSED_DOCS_FILENAME
    docs = load_preprocessed_documents(pre_path)
    explicit_stem: bool | None = getattr(args, "stem", None)
    _, artifact = run_indexing_pipeline(
        docs,
        artifact_dir=work_dir,
        stem=explicit_stem,
    )
    print(
        f"Indexación completada: N={artifact.N} vocab_size={artifact.vocab_size} "
        f"mean_doc_length={artifact.mean_doc_length:.2f} stem={artifact.stem} -> {work_dir}"
    )
    return 0


def _handle_retrieve(args: argparse.Namespace, cfg: PipelineConfig, work_dir: Path) -> int:
    store, artifact = load_indexing_artifacts(work_dir)
    if args.stem is not None and args.stem != artifact.stem:
        raise ValueError(
            f"Stemming flag mismatch: --stem={args.stem} but indexed artifact has stem={artifact.stem}."
        )

    models = SUPPORTED_MODELS if args.model == "all" else (args.model,)
    query: str | None = args.query

    if query is not None:
        models_out: dict[str, dict[str, Any]] = {}
        for m in models:
            payload = run_retrieval_pipeline(
                index_artifact=artifact,
                document_store=store,
                query=query,
                model=m,
                top_k=cfg.top_k,
                k1=cfg.bm25_k1,
                b=cfg.bm25_b,
                stem=artifact.stem,
                output_path=work_dir / results_filename(m),
            )
            models_out[m] = payload
            _print_single_query_hits(m, payload)

        combined: dict[str, Any] = (
            {
                "model": "all",
                "stem": artifact.stem,
                "top_k": cfg.top_k,
                "query": query,
                "models": models_out,
            }
            if args.model == "all"
            else models_out[args.model]
        )
        save_results(combined, work_dir / "results.json")
        return 0

    dataset = load_beir_dataset(cfg.dataset)
    models_out = {}
    summary_rows: list[tuple[str, dict[str, float]]] = []
    for m in models:
        payload = run_retrieval_pipeline(
            index_artifact=artifact,
            document_store=store,
            queries=dataset.queries,
            qrels=dataset.qrels,
            model=m,
            top_k=cfg.top_k,
            k1=cfg.bm25_k1,
            b=cfg.bm25_b,
            stem=artifact.stem,
            output_path=work_dir / results_filename(m),
        )
        models_out[m] = payload
        summary_rows.append((m, payload["summary"]))

    if args.model == "all":
        save_results(
            {
                "dataset": dataset.name,
                "split": dataset.split,
                "model": "all",
                "stem": artifact.stem,
                "top_k": cfg.top_k,
                "models": models_out,
            },
            work_dir / "results.json",
        )
    else:
        single_payload = dict(models_out[args.model])
        single_payload["dataset"] = dataset.name
        single_payload["split"] = dataset.split
        save_results(single_payload, work_dir / "results.json")

    print(f"Resultados ({dataset.name}/{dataset.split}, stem={artifact.stem}, top_k={cfg.top_k}):")
    print(_format_metrics_table(summary_rows))
    return 0


def _handle_run_all(args: argparse.Namespace, cfg: PipelineConfig, work_dir: Path) -> int:
    result = run_end_to_end(
        config=cfg,
        model=args.model,
        query=args.query,
        work_dir=work_dir,
    )
    if args.query is not None:
        if args.model == "all":
            for m, payload in result["models"].items():
                _print_single_query_hits(m, payload)
        else:
            _print_single_query_hits(args.model, result)
        return 0

    if args.model == "all":
        rows = [(m, payload["summary"]) for m, payload in result["models"].items()]
    else:
        rows = [(args.model, result["summary"])]

    print(
        f"Flujo completo ({result['dataset']}/{result['split']}, "
        f"stem={result['stem']}, top_k={result['top_k']}) -> {work_dir}"
    )
    print(_format_metrics_table(rows))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning exit code 0 on success or non-zero on error."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        cfg, work_dir = _resolve_config(args)
        if args.command == "preprocess":
            return _handle_preprocess(cfg, work_dir)
        if args.command == "index":
            return _handle_index(args, work_dir)
        if args.command == "retrieve":
            return _handle_retrieve(args, cfg, work_dir)
        if args.command == "run-all":
            return _handle_run_all(args, cfg, work_dir)
        parser.error(f"Unknown command: {args.command}")
        return 2
    except (FileNotFoundError, ValueError, TypeError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
