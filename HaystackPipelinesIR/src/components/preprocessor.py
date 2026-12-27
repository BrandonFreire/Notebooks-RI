"""English lexical preprocessing utilities and Haystack component."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

import nltk
from haystack import Document, component, default_from_dict, default_to_dict
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize

_NLTK_RESOURCES = (
    ("tokenizers/punkt_tab", "punkt_tab"),
    ("corpora/stopwords", "stopwords"),
)
_SEPARATORS = re.compile(r"[\W_]+")
_stemmer = PorterStemmer()


def ensure_nltk_resources() -> None:
    """Download required NLTK resources only when missing locally."""
    for resource_path, package_name in _NLTK_RESOURCES:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            nltk.download(package_name, quiet=True)


setup_nltk = ensure_nltk_resources


@lru_cache(maxsize=1)
def _get_stopwords() -> frozenset[str]:
    ensure_nltk_resources()
    return frozenset(stopwords.words("english"))


@lru_cache(maxsize=100_000)
def _stem(token: str) -> str:
    return _stemmer.stem(token)


def alnum_pieces(token: str) -> list[str]:
    """Split non-alphanumeric tokens into alphanumeric pieces; drop contraction 'n't'."""
    if token.isalnum():
        return [token]
    if token == "n't":
        return []
    return [piece for piece in _SEPARATORS.split(token) if piece]


def preprocess_tokens(text: str | None, stem: bool = False) -> list[str]:
    """Lowercase, tokenize, split punctuation, filter stopwords, and optionally stem."""
    if not isinstance(stem, bool):
        raise TypeError(f"stem must be bool, got {type(stem).__name__}")
    if text is None:
        return []
    if not isinstance(text, str):
        raise TypeError(f"text must be str or None, got {type(text).__name__}")
    if not text or not text.strip():
        return []

    stop_words = _get_stopwords()
    tokens = [
        piece
        for token in word_tokenize(text.lower())
        for piece in alnum_pieces(token)
        if piece not in stop_words
    ]
    if stem:
        return [_stem(token) for token in tokens]
    return tokens


preprocess_text = preprocess_tokens


@component
class LexicalPreprocessor:
    """Haystack component that applies English lexical preprocessing to Documents."""

    def __init__(self, stem: bool = False) -> None:
        if not isinstance(stem, bool):
            raise TypeError(f"stem must be bool, got {type(stem).__name__}")
        self.stem = stem

    def to_dict(self) -> dict[str, Any]:
        return default_to_dict(self, stem=self.stem)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LexicalPreprocessor:
        return default_from_dict(cls, data)

    @component.output_types(documents=list[Document])
    def run(self, documents: list[Document]) -> dict[str, list[Document]]:
        processed: list[Document] = []
        for doc in documents:
            if not isinstance(doc, Document):
                raise TypeError(f"Expected haystack.Document, got {type(doc).__name__}")
            if not isinstance(doc.id, str) or not doc.id.strip():
                raise ValueError(f"Document.id must be a non-empty string, got {doc.id!r}")

            meta_in = dict(doc.meta) if doc.meta else {}
            title = "" if meta_in.get("title") is None else str(meta_in.get("title"))

            if meta_in.get("raw_text") is not None:
                raw_text = str(meta_in["raw_text"])
            elif doc.content is not None and doc.content != "":
                if title and not doc.content.startswith(title):
                    raw_text = f"{title} {doc.content}".strip()
                else:
                    raw_text = doc.content
            elif "text" in meta_in and meta_in["text"] is not None:
                raw_text = f"{title} {str(meta_in['text'])}".strip()
            else:
                raw_text = title

            tokens = preprocess_tokens(raw_text, stem=self.stem)
            new_meta = {
                **meta_in,
                "title": title,
                "raw_text": raw_text,
                "tokens": tokens,
                "stem": self.stem,
            }
            processed.append(
                Document(
                    id=doc.id,
                    content=" ".join(tokens),
                    meta=new_meta,
                )
            )

        return {"documents": processed}
