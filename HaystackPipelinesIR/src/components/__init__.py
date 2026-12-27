"""Custom Haystack components for lexical preprocessing, indexing, retrieval, and evaluation."""

from __future__ import annotations

from haystack.core.serialization import allow_deserialization_module

from src.components.evaluator import (
    METRIC_KEYS,
    MIN_RELEVANT_SCORE,
    IREvaluator,
    evaluate_rankings,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    summarize_metrics,
)
from src.components.indexer import InvertedIndexArtifact, InvertedIndexBuilder
from src.components.preprocessor import (
    LexicalPreprocessor,
    alnum_pieces,
    ensure_nltk_resources,
    preprocess_text,
    preprocess_tokens,
    setup_nltk,
)
from src.components.retrievers import (
    SUPPORTED_MODELS,
    LexicalQueryPreprocessor,
    MultiModelRetriever,
)

allow_deserialization_module("src.components")

__all__ = [
    "IREvaluator",
    "InvertedIndexArtifact",
    "InvertedIndexBuilder",
    "LexicalPreprocessor",
    "LexicalQueryPreprocessor",
    "METRIC_KEYS",
    "MIN_RELEVANT_SCORE",
    "MultiModelRetriever",
    "SUPPORTED_MODELS",
    "alnum_pieces",
    "ensure_nltk_resources",
    "evaluate_rankings",
    "ndcg_at_k",
    "precision_at_k",
    "preprocess_text",
    "preprocess_tokens",
    "recall_at_k",
    "setup_nltk",
    "summarize_metrics",
]
