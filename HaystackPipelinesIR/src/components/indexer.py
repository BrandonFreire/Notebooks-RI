"""Inverted index artifact model and Haystack indexing component."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from haystack import Document, component, default_from_dict, default_to_dict

from src.components.preprocessor import preprocess_tokens


@dataclass(frozen=True)
class InvertedIndexArtifact:
    """In-memory and JSON-serializable inverted index artifact."""

    stem: bool
    N: int
    postings: dict[str, dict[str, int]]
    df: dict[str, int]
    doc_lengths: dict[str, int]

    def __post_init__(self) -> None:
        if not isinstance(self.stem, bool):
            raise TypeError(f"InvertedIndexArtifact.stem must be bool, got {type(self.stem).__name__}")
        if isinstance(self.N, bool) or not isinstance(self.N, int) or self.N < 0:
            raise ValueError(f"InvertedIndexArtifact.N must be a non-negative int, got {self.N!r}")
        if not isinstance(self.postings, dict):
            raise TypeError("InvertedIndexArtifact.postings must be a dict")
        if not isinstance(self.df, dict):
            raise TypeError("InvertedIndexArtifact.df must be a dict")
        if not isinstance(self.doc_lengths, dict):
            raise TypeError("InvertedIndexArtifact.doc_lengths must be a dict")
        if len(self.doc_lengths) != self.N:
            raise ValueError(
                f"Inconsistent N={self.N} and len(doc_lengths)={len(self.doc_lengths)}"
            )

        for doc_id, length in self.doc_lengths.items():
            if not isinstance(doc_id, str) or not doc_id.strip():
                raise ValueError(f"Invalid doc_id in doc_lengths: {doc_id!r}")
            if isinstance(length, bool) or not isinstance(length, int) or length < 0:
                raise ValueError(
                    f"doc_lengths[{doc_id!r}] must be a non-negative int, got {length!r}"
                )

        if set(self.df.keys()) != set(self.postings.keys()):
            raise ValueError("df keys and postings keys must match exactly")

        for term, doc_tfs in self.postings.items():
            if not isinstance(term, str) or not term:
                raise ValueError(f"Invalid term in postings: {term!r}")
            if not isinstance(doc_tfs, dict) or not doc_tfs:
                raise ValueError(f"postings[{term!r}] must be a non-empty dict")
            term_df = self.df[term]
            if isinstance(term_df, bool) or not isinstance(term_df, int) or term_df != len(doc_tfs):
                raise ValueError(
                    f"df[{term!r}]={term_df!r} does not match len(postings[{term!r}])={len(doc_tfs)}"
                )
            for doc_id, tf in doc_tfs.items():
                if doc_id not in self.doc_lengths:
                    raise ValueError(
                        f"Posting for term {term!r} references unknown doc_id {doc_id!r}"
                    )
                if isinstance(tf, bool) or not isinstance(tf, int) or tf <= 0:
                    raise ValueError(
                        f"postings[{term!r}][{doc_id!r}] must be a positive int, got {tf!r}"
                    )

    @property
    def vocab_size(self) -> int:
        return len(self.df)

    @property
    def mean_doc_length(self) -> float:
        return sum(self.doc_lengths.values()) / self.N if self.N else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "stem": self.stem,
            "N": self.N,
            "postings": {term: dict(doc_tfs) for term, doc_tfs in self.postings.items()},
            "df": dict(self.df),
            "doc_lengths": dict(self.doc_lengths),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> InvertedIndexArtifact:
        if not isinstance(data, Mapping):
            raise TypeError(f"Expected Mapping for InvertedIndexArtifact, got {type(data).__name__}")

        required = {"stem", "N", "postings", "df", "doc_lengths"}
        missing = required - set(data.keys())
        if missing:
            raise ValueError(f"Missing required InvertedIndexArtifact fields: {sorted(missing)}")

        raw_postings = data["postings"]
        raw_df = data["df"]
        raw_doc_lengths = data["doc_lengths"]

        if not isinstance(raw_postings, Mapping):
            raise TypeError("InvertedIndexArtifact.postings must be a mapping")
        if not isinstance(raw_df, Mapping):
            raise TypeError("InvertedIndexArtifact.df must be a mapping")
        if not isinstance(raw_doc_lengths, Mapping):
            raise TypeError("InvertedIndexArtifact.doc_lengths must be a mapping")

        postings: dict[str, dict[str, int]] = {}
        for term, doc_tfs in raw_postings.items():
            if not isinstance(doc_tfs, Mapping):
                raise TypeError(f"postings[{term!r}] must be a mapping")
            postings[term] = dict(doc_tfs)

        return cls(
            stem=data["stem"],
            N=data["N"],
            postings=postings,
            df=dict(raw_df),
            doc_lengths=dict(raw_doc_lengths),
        )


@component
class InvertedIndexBuilder:
    """Haystack component that builds an InvertedIndexArtifact from Documents."""

    def __init__(self, stem: bool | None = None) -> None:
        if stem is not None and not isinstance(stem, bool):
            raise TypeError(f"stem must be bool or None, got {type(stem).__name__}")
        self.stem = stem

    def to_dict(self) -> dict[str, Any]:
        return default_to_dict(self, stem=self.stem)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> InvertedIndexBuilder:
        return default_from_dict(cls, data)

    @component.output_types(documents=list[Document], index_artifact=InvertedIndexArtifact)
    def run(self, documents: list[Document]) -> dict[str, Any]:
        seen_stems: set[bool] = set()
        for doc in documents:
            if not isinstance(doc, Document):
                raise TypeError(f"Expected haystack.Document, got {type(doc).__name__}")
            if not isinstance(doc.id, str) or not doc.id.strip():
                raise ValueError(f"Document.id must be a non-empty string, got {doc.id!r}")
            if doc.meta and "stem" in doc.meta and doc.meta["stem"] is not None:
                doc_stem = doc.meta["stem"]
                if not isinstance(doc_stem, bool):
                    raise TypeError(
                        f"Document {doc.id!r} meta['stem'] must be bool, got {type(doc_stem).__name__}"
                    )
                seen_stems.add(doc_stem)

        if len(seen_stems) > 1:
            raise ValueError("Mixed 'stem' metadata values found across input documents.")
        if self.stem is not None and seen_stems:
            doc_stem = next(iter(seen_stems))
            if doc_stem != self.stem:
                raise ValueError(
                    f"Document meta['stem']={doc_stem} does not match InvertedIndexBuilder(stem={self.stem})."
                )

        resolved_stem = (
            self.stem
            if self.stem is not None
            else (next(iter(seen_stems)) if seen_stems else False)
        )

        # Match DocumentWriter(policy=DuplicatePolicy.OVERWRITE) last-wins semantics.
        deduped: dict[str, Document] = {doc.id: doc for doc in documents}

        postings: dict[str, dict[str, int]] = {}
        df: dict[str, int] = {}
        doc_lengths: dict[str, int] = {}

        for doc_id, doc in deduped.items():
            meta = doc.meta or {}
            if "tokens" in meta and meta["tokens"] is not None:
                raw_tokens = meta["tokens"]
                if isinstance(raw_tokens, (str, bytes, bytearray)) or not isinstance(
                    raw_tokens, Sequence
                ):
                    raise TypeError(
                        f"Document {doc_id!r} meta['tokens'] must be a sequence of strings."
                    )
                tokens: list[str] = []
                for tok in raw_tokens:
                    if not isinstance(tok, str):
                        raise TypeError(
                            f"Document {doc_id!r} meta['tokens'] must contain only str, got {type(tok).__name__}"
                        )
                    tokens.append(tok)
            else:
                if doc.content is not None and doc.content != "":
                    text = doc.content
                else:
                    title = "" if meta.get("title") is None else str(meta.get("title"))
                    body = "" if meta.get("text") is None else str(meta.get("text"))
                    text = f"{title} {body}".strip()
                tokens = preprocess_tokens(text, stem=resolved_stem)

            doc_lengths[doc_id] = len(tokens)
            for term, tf in Counter(tokens).items():
                postings.setdefault(term, {})[doc_id] = tf
                df[term] = df.get(term, 0) + 1

        artifact = InvertedIndexArtifact(
            stem=resolved_stem,
            N=len(deduped),
            postings=postings,
            df=df,
            doc_lengths=doc_lengths,
        )
        return {
            "documents": list(deduped.values()),
            "index_artifact": artifact,
        }
