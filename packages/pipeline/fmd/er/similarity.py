"""Stage 3 — similarity scoring (brief §10).

Token/character similarity (``difflib``, always available), alias-type-aware
comparison and an optional embedding path behind a capability gate. The output
is a heuristic, calibrated-ish probability plus the features that produced it,
so a reviewer can audit a merge.

Lexical features are the default and always run. Embeddings are an explicit
choice (``similarity.use_embeddings``) and are never a fallback: when they are
requested but no backend is configured, or the backend fails at runtime, the
scorer raises (``EmbeddingsUnavailable`` / ``EmbeddingError``) instead of
silently scoring lexically. Backend selection is config/env driven
(``FMD_EMBED_PROVIDER``) through :meth:`EmbeddingScorer.from_models`, never a
code branch (see ``fmd.llm.embeddings``).

This is not yet Fellegi–Sunter: there are no configured m/u priors (see report).
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from typing import Any, Protocol

from fmd.er.config import ERConfig, Lexicon, SimilarityConfig
from fmd.er.normalise import normalise_name, normalise_text
from fmd.er.types import (
    Alias,
    EntityCandidate,
    Mention,
    NormalisedName,
    ScoredCandidate,
    SimilarityFeatures,
)


def similarity_backend() -> str:
    """The one similarity implementation, recorded in audit output."""
    return "difflib"


def token_jaccard(left: Sequence[str], right: Sequence[str]) -> float:
    a, b = set(left), set(right)
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _difflib_ratio(a: str, b: str) -> float:
    from difflib import SequenceMatcher

    return SequenceMatcher(None, a, b).ratio()


def char_ratio(a: str, b: str) -> float:
    """Character-level similarity in [0, 1]."""
    if not a or not b:
        return 0.0
    return _difflib_ratio(a, b)


def token_ratio(a: str, b: str) -> float:
    """Token-sort similarity in [0, 1]."""
    if not a or not b:
        return 0.0
    left = " ".join(sorted(a.split()))
    right = " ".join(sorted(b.split()))
    return _difflib_ratio(left, right)


class EmbeddingBackend(Protocol):
    name: str

    def similarity(self, left: str, right: str) -> float: ...


class RouterEmbeddings:
    """Adapter from an ``fmd.llm`` embedding backend to pairwise similarity.

    Wraps any ``fmd.llm.embeddings.EmbeddingBackend`` (OpenAI-compatible HTTP or
    the in-process CPU backend) with a per-text vector cache, so repeated names
    inside one run cost one embed call each. Cosine similarity is clamped to
    [0, 1] like every other feature.
    """

    name: str

    def __init__(self, backend: Any, *, cache: dict[str, list[float]] | None = None) -> None:
        self._backend = backend
        self.name = f"router:{backend.name}:{getattr(backend, 'model', '')}".rstrip(":")
        self._vectors = cache if cache is not None else {}

    def _embed(self, texts: Sequence[str]) -> None:
        missing = [text for text in texts if text not in self._vectors]
        if not missing:
            return
        batch = self._backend.embed(missing)
        for text, vector in zip(missing, batch.vectors, strict=True):
            self._vectors[text] = list(vector)

    def similarity(self, left: str, right: str) -> float:
        self._embed([left, right])
        return cosine(self._vectors[left], self._vectors[right])


class EmbeddingScorer:
    """Capability-gated embedding similarity with an in-memory pair cache.

    ``mode`` is the surfaced contract: ``"embeddings"`` while the backend
    works, ``"embeddings_unavailable"`` (with ``reason`` naming the exact
    missing piece) when constructed as an explicit unavailable marker. There
    is no automatic lexical fallback: an unavailable or failing backend raises
    from :meth:`similarity`; callers that want lexical scoring disable
    ``similarity.use_embeddings`` instead of relying on a degraded embedder.
    """

    #: Canonical mode token, mirrored in run summaries and audit output.
    MODE_EMBEDDINGS = "embeddings"
    MODE_UNAVAILABLE = "embeddings_unavailable"

    def __init__(
        self,
        backend: EmbeddingBackend | None = None,
        *,
        cache: dict[str, float] | None = None,
        reason: str | None = None,
    ) -> None:
        from fmd.llm.embeddings import EmbeddingsUnavailable

        if backend is None and reason is None:
            raise EmbeddingsUnavailable(
                "no embedding backend: build one from the registry with "
                "EmbeddingScorer.from_models(models), or disable "
                "similarity.use_embeddings to score lexically"
            )
        self.reason: str | None = reason
        self.backend = backend
        self._cache = cache if cache is not None else {}

    @classmethod
    def from_models(
        cls,
        models: Any,
        *,
        cache: dict[str, float] | None = None,
    ) -> EmbeddingScorer:
        """Build the scorer from the registry's ``embed`` profile (config/env).

        A missing backend/model raises ``EmbeddingsUnavailable`` with the
        factory's remediation message: embeddings are an explicit choice, so
        an unusable choice is an error, never a silent lexical run.
        """
        from fmd.llm.embeddings import build_embedding_backend

        backend = build_embedding_backend(models)
        return cls(backend=RouterEmbeddings(backend), cache=cache)

    @property
    def available(self) -> bool:
        return self.backend is not None

    @property
    def mode(self) -> str:
        """``"embeddings"`` when the backend works, else ``embeddings_unavailable``."""
        return self.MODE_EMBEDDINGS if self.available else self.MODE_UNAVAILABLE

    def similarity(self, left: str, right: str) -> float:
        from fmd.llm.embeddings import EmbeddingError, EmbeddingsUnavailable

        backend = self.backend
        if backend is None:
            raise EmbeddingsUnavailable(
                self.reason or "no embedding backend is configured for this scorer"
            )
        digest = hashlib.sha256(f"{backend.name}\x00{left}\x00{right}".encode()).hexdigest()
        if digest in self._cache:
            return self._cache[digest]
        try:
            score = max(0.0, min(1.0, float(backend.similarity(left, right))))
        except Exception as exc:  # noqa: BLE001 - re-raised with backend context
            raise EmbeddingError(
                "embedding_backend_failed",
                f"{backend.name} failed to score a pair: {type(exc).__name__}: {exc}",
            ) from exc
        self._cache[digest] = score
        return score


def _candidate_forms(
    candidate: EntityCandidate,
    lexicon: Lexicon,
) -> list[tuple[Alias | None, NormalisedName]]:
    forms: list[tuple[Alias | None, NormalisedName]] = [
        (None, normalise_name(candidate.canonical_name, lexicon))
    ]
    forms.extend((alias, normalise_name(alias.alias, lexicon)) for alias in candidate.aliases)
    return forms


def _acronym_match(
    mention: NormalisedName,
    form: NormalisedName,
) -> float:
    if len(form.tokens) == 1 and form.tokens[0] in mention.acronyms:
        return 1.0
    if len(mention.tokens) == 1 and mention.tokens[0] in form.acronyms:
        return 1.0
    if mention.text == form.text:
        return 0.0  # identical names are handled by token/char similarity
    return 0.0


def _context(
    mention: Mention,
    candidate: EntityCandidate,
    lexicon: Lexicon,
) -> tuple[dict[str, float | None], dict[str, float]]:
    pairs = {
        "state": (mention.state, candidate.state),
        "city": (mention.city, candidate.city),
        "pincode": (mention.pincode, candidate.pincode),
    }
    matches: dict[str, float | None] = {}
    conflicts: dict[str, float] = {}
    for name, (left, right) in pairs.items():
        if not left or not right:
            matches[name] = None
            conflicts[name] = 0.0
            continue
        equal = normalise_text(str(left), lexicon) == normalise_text(str(right), lexicon)
        matches[name] = 1.0 if equal else 0.0
        conflicts[name] = 0.0 if equal else 1.0
    return matches, conflicts


def _context_value(matches: dict[str, float | None]) -> float:
    known = [value for value in matches.values() if value is not None]
    if not known:
        return 0.5  # no context evidence: neutral, never a penalty
    return sum(known) / len(known)


def score_pair(
    mention: Mention,
    mention_norm: NormalisedName,
    candidate: EntityCandidate,
    *,
    config: SimilarityConfig | None = None,
    lexicon: Lexicon | None = None,
    embedder: EmbeddingScorer | None = None,
) -> ScoredCandidate:
    """Score one mention/candidate pair and return the features used."""
    cfg = config or SimilarityConfig()
    lex = lexicon or Lexicon.default()
    forms = _candidate_forms(candidate, lex)

    best_alias: Alias | None = None
    best_form = forms[0][1]
    best_name_score = -1.0
    best_acronym = 0.0
    best_token = 0.0
    best_char = 0.0
    for alias, form in forms:
        tokens = token_jaccard(mention_norm.tokens, form.tokens)
        chars = char_ratio(mention_norm.text, form.text)
        name_score = cfg.token_weight * tokens + cfg.char_weight * chars
        acronym = _acronym_match(mention_norm, form)
        if acronym:
            name_score = max(name_score, cfg.acronym_score)
        alias_type = alias.alias_type if alias is not None else None
        if alias is not None:
            name_score *= cfg.alias_type_weights.get(alias_type or "", 1.0)
        if name_score > best_name_score:
            best_name_score = name_score
            best_alias = alias
            best_form = form
            best_acronym = acronym
            best_token = tokens
            best_char = chars

    matches, conflicts = _context(mention, candidate, lex)
    embedding: float | None = None
    if cfg.use_embeddings:
        from fmd.llm.embeddings import EmbeddingsUnavailable

        if embedder is None:
            raise EmbeddingsUnavailable(
                "similarity.use_embeddings is enabled but no embedder was supplied; "
                "pass EmbeddingScorer.from_models(models) or disable it for lexical scoring"
            )
        embedding = embedder.similarity(mention_norm.text, best_form.text)
        best_name_score = max(best_name_score, embedding * cfg.embedding_weight)

    score = best_name_score + cfg.context_weight * _context_value(matches)
    if conflicts["state"]:
        score *= cfg.state_conflict_penalty
    if conflicts["city"]:
        score *= cfg.city_conflict_penalty
    if conflicts["pincode"]:
        score *= cfg.pincode_conflict_penalty
    score = max(0.0, min(1.0, round(score, 6)))

    features = SimilarityFeatures(
        token_jaccard=round(best_token, 6),
        char_ratio=round(best_char, 6),
        acronym_match=best_acronym,
        embedding=None if embedding is None else round(embedding, 6),
        state_match=matches["state"],
        city_match=matches["city"],
        pincode_match=matches["pincode"],
        state_conflict=conflicts["state"],
        city_conflict=conflicts["city"],
        pincode_conflict=conflicts["pincode"],
    )
    return ScoredCandidate(
        candidate=candidate,
        score=score,
        band="adjudicate",  # decided later, in decide.band_for
        features=features,
        matched_alias=best_alias.alias if best_alias is not None else None,
        matched_alias_type=best_alias.alias_type if best_alias is not None else None,
        similarity_method=similarity_backend(),
    )


def score_pairs(
    mention: Mention,
    mention_norm: NormalisedName,
    candidates: Sequence[EntityCandidate],
    *,
    config: ERConfig | None = None,
    embedder: EmbeddingScorer | None = None,
) -> list[ScoredCandidate]:
    cfg = config or ERConfig()
    scored = [
        score_pair(
            mention,
            mention_norm,
            candidate,
            config=cfg.similarity,
            lexicon=cfg.lexicon,
            embedder=embedder,
        )
        for candidate in candidates
    ]
    scored.sort(key=lambda item: (-item.score, candidate_sort_key(item.candidate)))
    return scored


def candidate_sort_key(candidate: EntityCandidate) -> tuple[int, int, str]:
    return (
        1 if candidate.entity_id is None else 0,
        candidate.entity_id if candidate.entity_id is not None else 0,
        candidate.canonical_name,
    )


def cosine(left: Sequence[float], right: Sequence[float]) -> float:
    """Cosine similarity for callers that already hold vectors."""
    if not left or not right:
        return 0.0
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    norm = math.sqrt(sum(a * a for a in left)) * math.sqrt(sum(b * b for b in right))
    return 0.0 if norm == 0 else max(0.0, min(1.0, dot / norm))


__all__ = [
    "EmbeddingBackend",
    "EmbeddingScorer",
    "RouterEmbeddings",
    "candidate_sort_key",
    "char_ratio",
    "cosine",
    "score_pair",
    "score_pairs",
    "similarity_backend",
    "token_jaccard",
    "token_ratio",
]
