"""Stage 2 — candidate blocking (brief §10).

Exactly one pinned backend from ``BlockingConfig.backend`` runs
(``deterministic`` or ``duckdb``); there is no ``auto`` resolution, priority
table or fallback to another backend (invariant 12). A named backend that is
missing raises :class:`CapabilityUnavailable` naming the dependency and the
install command.

Deterministic keys are ``(state, first token)`` and ``(pincode, soundex)`` plus
weak token/soundex keys for recall. A mention that matches no candidate keeps an
empty pair list and is recorded in ``BlockingResult.empty_mentions``; it is never
expanded to all candidates.
"""

from __future__ import annotations

import importlib.util
import logging
from collections.abc import Sequence

from fmd.er.config import BlockingConfig, Lexicon
from fmd.er.normalise import Transliterator, blocking_keys, normalise_name
from fmd.er.types import BlockingResult, EntityCandidate, Mention

LOGGER = logging.getLogger(__name__)

CAPABILITY_MODULES = {"duckdb": "duckdb"}


class CapabilityUnavailable(RuntimeError):
    """Raised when a configured ER backend is not installed."""

    def __init__(self, capability: str, detail: str = "") -> None:
        self.capability = capability
        message = f"capability {capability!r} is unavailable"
        if detail:
            message = f"{message}: {detail}"
        super().__init__(message)


def capability_available(name: str) -> bool:
    module = CAPABILITY_MODULES.get(name, name)
    return importlib.util.find_spec(module) is not None


def duckdb_available() -> bool:
    return capability_available("duckdb")


def resolve_backend(backend: str) -> str:
    """Validate a pinned backend name; no auto-resolution or priority list."""

    if backend not in {"deterministic", "duckdb"}:
        raise CapabilityUnavailable(
            backend, "pin blocking.backend to 'deterministic' or 'duckdb'"
        )
    return backend


def _name_keys(
    text: str,
    *,
    state: str | None,
    pincode: str | None,
    config: BlockingConfig,
    lexicon: Lexicon,
    transliterate: Transliterator | None = None,
):
    normalised = normalise_name(text, lexicon, transliterate=transliterate)
    return blocking_keys(
        normalised, state=state, pincode=pincode, config=config, lexicon=lexicon
    ).keys


def _mention_keys(
    mention: Mention,
    *,
    config: BlockingConfig,
    lexicon: Lexicon,
    transliterate: Transliterator | None = None,
) -> tuple[str, ...]:
    forms = [mention.text, *(alias.alias for alias in mention.aliases)]
    keys: list[str] = []
    for form in forms:
        keys.extend(
            _name_keys(
                form,
                state=mention.state,
                pincode=mention.pincode,
                config=config,
                lexicon=lexicon,
                transliterate=transliterate,
            )
        )
    return tuple(dict.fromkeys(keys))


def _candidate_keys(
    candidate: EntityCandidate,
    *,
    config: BlockingConfig,
    lexicon: Lexicon,
    transliterate: Transliterator | None = None,
) -> tuple[str, ...]:
    forms = [candidate.canonical_name, *(alias.alias for alias in candidate.aliases)]
    keys: list[str] = []
    for form in forms:
        keys.extend(
            _name_keys(
                form,
                state=candidate.state,
                pincode=candidate.pincode,
                config=config,
                lexicon=lexicon,
                transliterate=transliterate,
            )
        )
    return tuple(dict.fromkeys(keys))


def _pairs_from_keys(
    mention_keys: Sequence[tuple[str, ...]],
    candidate_keys: Sequence[tuple[str, ...]],
) -> dict[str, list[int]]:
    index: dict[str, list[int]] = {}
    for position, keys in enumerate(candidate_keys):
        for key in keys:
            index.setdefault(key, []).append(position)
    pairs: dict[str, list[int]] = {}
    for position, keys in enumerate(mention_keys):
        found: set[int] = set()
        for key in keys:
            found.update(index.get(key, ()))
        pairs[str(position)] = sorted(found)
    return pairs


def _empty_mentions(
    mentions: Sequence[Mention],
    pairs: dict[str, list[int]],
) -> list[str]:
    """Mentions with no blocked candidate, recorded explicitly (never expanded)."""
    return [mention.text for position, mention in enumerate(mentions) if not pairs[str(position)]]


def block_deterministic(
    mentions: Sequence[Mention],
    candidates: Sequence[EntityCandidate],
    *,
    config: BlockingConfig | None = None,
    lexicon: Lexicon | None = None,
) -> BlockingResult:
    cfg = config or BlockingConfig()
    lex = lexicon or Lexicon.default()
    mention_keys = [_mention_keys(m, config=cfg, lexicon=lex) for m in mentions]
    candidate_keys = [_candidate_keys(c, config=cfg, lexicon=lex) for c in candidates]
    pairs = _pairs_from_keys(mention_keys, candidate_keys)
    return BlockingResult(
        backend="deterministic",
        pairs=pairs,
        keys={str(i): list(keys) for i, keys in enumerate(mention_keys)},
        reason="deterministic keys (state+token, pincode+soundex, token, soundex)",
        empty_mentions=_empty_mentions(mentions, pairs),
    )


def _duckdb_pairs(
    mention_keys: Sequence[tuple[str, ...]],
    candidate_keys: Sequence[tuple[str, ...]],
    *,
    backend: str,
) -> tuple[dict[str, list[int]], str]:
    try:
        import duckdb
    except ImportError as exc:  # pragma: no cover - exercised only with er extra
        raise CapabilityUnavailable("duckdb", str(exc)) from exc

    mention_rows = [
        (int(position), key) for position, keys in enumerate(mention_keys) for key in keys
    ]
    candidate_rows = [
        (int(position), key) for position, keys in enumerate(candidate_keys) for key in keys
    ]
    connection = duckdb.connect(database=":memory:")
    try:
        connection.execute("CREATE TABLE mention_keys (mention_id INTEGER, key VARCHAR)")
        connection.execute("CREATE TABLE candidate_keys (candidate_id INTEGER, key VARCHAR)")
        if mention_rows:
            connection.executemany("INSERT INTO mention_keys VALUES (?, ?)", mention_rows)
        if candidate_rows:
            connection.executemany("INSERT INTO candidate_keys VALUES (?, ?)", candidate_rows)
        rows = connection.execute(
            "SELECT DISTINCT m.mention_id, c.candidate_id FROM mention_keys m "
            "JOIN candidate_keys c USING (key) ORDER BY m.mention_id, c.candidate_id"
        ).fetchall()
    finally:
        connection.close()
    pairs: dict[str, list[int]] = {str(i): [] for i in range(len(mention_keys))}
    for mention_id, candidate_id in rows:
        pairs[str(int(mention_id))].append(int(candidate_id))
    return pairs, backend


def block_duckdb(
    mentions: Sequence[Mention],
    candidates: Sequence[EntityCandidate],
    *,
    config: BlockingConfig | None = None,
    lexicon: Lexicon | None = None,
) -> BlockingResult:
    """DuckDB-backed exact-key pair generation (capability-gated)."""
    if not duckdb_available():
        raise CapabilityUnavailable("duckdb", "install the `er` extra: uv sync --extra er")
    cfg = config or BlockingConfig()
    lex = lexicon or Lexicon.default()
    mention_keys = [_mention_keys(m, config=cfg, lexicon=lex) for m in mentions]
    candidate_keys = [_candidate_keys(c, config=cfg, lexicon=lex) for c in candidates]
    pairs, backend = _duckdb_pairs(mention_keys, candidate_keys, backend="duckdb")
    return BlockingResult(
        backend=backend,  # type: ignore[arg-type]
        pairs=pairs,
        keys={str(i): list(keys) for i, keys in enumerate(mention_keys)},
        reason="duckdb exact-key join",
        empty_mentions=_empty_mentions(mentions, pairs),
    )


def _with_seeded_entities(
    result: BlockingResult,
    mentions: Sequence[Mention],
    candidates: Sequence[EntityCandidate],
    seed_entity_ids: Sequence[int],
) -> BlockingResult:
    """Add the hinted entity to every mention's blocked pairs.

    A domain or inventory hint says which institution a document belongs to,
    but it is not a link: the seeded pair is only *scored* like any other, so a
    mention that does not resemble the hinted entity still rejects it. Blocking
    alone can miss the pair (a short name shares no key with the canonical
    name); that miss is the only thing the hint repairs.
    """
    wanted = {int(value) for value in seed_entity_ids}
    if not wanted:
        return result
    positions = [
        index
        for index, candidate in enumerate(candidates)
        if candidate.entity_id is not None and int(candidate.entity_id) in wanted
    ]
    if not positions:
        return result
    pairs = {key: sorted(set(value).union(positions)) for key, value in result.pairs.items()}
    return result.model_copy(
        update={"pairs": pairs, "empty_mentions": _empty_mentions(mentions, pairs)}
    )


def block(
    mentions: Sequence[Mention],
    candidates: Sequence[EntityCandidate],
    *,
    config: BlockingConfig | None = None,
    lexicon: Lexicon | None = None,
    logger: logging.Logger | None = None,
    seed_entity_ids: Sequence[int] = (),
) -> BlockingResult:
    """Run exactly the resolved backend. A missing backend fails; it never switches.

    ``seed_entity_ids`` unions those candidates into every mention's pair list
    (see :func:`_with_seeded_entities`); the backend itself decides nothing
    about them.
    """
    cfg = config or BlockingConfig()
    log = logger or LOGGER
    lex = lexicon or Lexicon.default()
    backend = resolve_backend(cfg.backend)
    log.debug("ER blocking backend: %s", backend)
    if backend == "duckdb":
        result = block_duckdb(mentions, candidates, config=cfg, lexicon=lex)
    else:
        result = block_deterministic(mentions, candidates, config=cfg, lexicon=lex)
    return _with_seeded_entities(result, mentions, candidates, seed_entity_ids)


__all__ = [
    "CapabilityUnavailable",
    "block",
    "block_deterministic",
    "block_duckdb",
    "capability_available",
    "duckdb_available",
    "resolve_backend",
]
