"""Stage 2 tests: blocking backends, single-backend resolution, explicit failures."""

from __future__ import annotations

from typing import Literal

import pytest
from er_support import candidates, er_config, lexicon
from pydantic import ValidationError

import fmd.er.blocking as blocking_module
from fmd.er.blocking import (
    CapabilityUnavailable,
    block,
    block_deterministic,
    block_duckdb,
    duckdb_available,
    resolve_backend,
)
from fmd.er.config import BlockingConfig
from fmd.er.types import BlockingResult, EntityCandidate, Mention


def _cfg(backend: Literal["deterministic", "duckdb"]) -> BlockingConfig:
    return BlockingConfig(backend=backend)


def test_deterministic_blocking_finds_alias_and_state_matches() -> None:
    mention = Mention(text="KGMU", state="Uttar Pradesh")
    result = block_deterministic(
        [mention], candidates(), config=_cfg("deterministic"), lexicon=lexicon()
    )
    assert result.backend == "deterministic"
    blocked_ids = {candidates()[index].entity_id for index in result.pairs["0"]}
    assert 1 in blocked_ids
    assert result.keys["0"]


def test_pincode_and_soundex_key_path() -> None:
    candidate = EntityCandidate(
        entity_id=42,
        canonical_name="Alpha Medical College",
        state="Bihar",
        pincode="800001",
    )
    mention = Mention(text="Alfa Medical College", pincode="800001")
    result = block_deterministic(
        [mention], [candidate], config=_cfg("deterministic"), lexicon=lexicon()
    )
    assert result.pairs["0"] == [0]
    assert any(key.startswith("pincode_soundex:800001") for key in result.keys["0"])


@pytest.mark.parametrize("backend", ["auto", "splink", "gpu"])
def test_auto_and_unpinned_backends_are_rejected(backend: str) -> None:
    """ARCH-20: no auto-resolution, priority table or splink relabelling."""

    with pytest.raises(ValidationError):
        BlockingConfig(backend=backend)  # type: ignore[arg-type]
    with pytest.raises(CapabilityUnavailable):
        resolve_backend(backend)
    assert not hasattr(blocking_module, "AUTO_BACKEND_PRIORITY")
    assert not hasattr(blocking_module, "block_splink")
    assert not hasattr(blocking_module, "splink_available")


def test_forced_primary_failure_fails_the_run_with_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(blocking_module, "duckdb_available", lambda: False)
    calls: list[str] = []

    def must_not_run(*args: object, **kwargs: object) -> BlockingResult:
        calls.append("another backend ran")
        raise AssertionError("a forced primary failure must never switch backend")

    monkeypatch.setattr(blocking_module, "block_deterministic", must_not_run)
    with pytest.raises(CapabilityUnavailable) as excinfo:
        block(
            [Mention(text="Delhi University", state="Delhi")],
            candidates(),
            config=_cfg("duckdb"),
            lexicon=lexicon(),
        )
    message = str(excinfo.value)
    assert "duckdb" in message
    assert "uv sync --extra er" in message
    assert calls == []


@pytest.mark.parametrize("backend", ["deterministic", "duckdb"])
def test_named_backend_is_not_reinterpreted(backend: str) -> None:
    assert resolve_backend(backend) == backend


def test_duckdb_backend_matches_deterministic_pairs_when_installed() -> None:
    if not duckdb_available():
        pytest.skip("duckdb not installed")
    mentions_ = [Mention(text="KGMU", state="Uttar Pradesh"), Mention(text="Delhi University")]
    duck = block_duckdb(mentions_, candidates(), config=_cfg("duckdb"), lexicon=lexicon())
    deterministic = block_deterministic(
        mentions_, candidates(), config=_cfg("deterministic"), lexicon=lexicon()
    )
    assert duck.backend == "duckdb"
    assert duck.pairs == deterministic.pairs
    assert duck.empty_mentions == deterministic.empty_mentions


def test_unmatched_mention_is_recorded_not_expanded_to_all_candidates() -> None:
    result = block_deterministic(
        [Mention(text="Zzzz Qqqq")],
        candidates(),
        config=_cfg("deterministic"),
        lexicon=lexicon(),
    )
    assert result.pairs == {"0": []}
    assert result.empty_mentions == ["Zzzz Qqqq"]


def test_mention_without_keys_is_recorded_explicitly() -> None:
    result = block_deterministic(
        [Mention(text="")],
        candidates(),
        config=_cfg("deterministic"),
        lexicon=lexicon(),
    )
    assert result.keys["0"] == []
    assert result.pairs == {"0": []}
    assert result.empty_mentions == [""]


def test_blocking_with_no_candidates_records_every_mention() -> None:
    result = block_deterministic(
        [Mention(text="Delhi University")], [], config=_cfg("deterministic"), lexicon=lexicon()
    )
    assert result.pairs == {"0": []}
    assert result.empty_mentions == ["Delhi University"]


def test_blocking_is_deterministic() -> None:
    mentions = [Mention(text="Delhi University", state="Delhi")]
    first = block_deterministic(
        mentions, candidates(), config=_cfg("deterministic"), lexicon=lexicon()
    )
    second = block_deterministic(
        mentions, candidates(), config=_cfg("deterministic"), lexicon=lexicon()
    )
    assert first.model_dump() == second.model_dump()
    assert first.pairs["0"] == sorted(first.pairs["0"])


def test_er_config_defaults_to_a_testable_backend_when_overridden() -> None:
    config = er_config(blocking={"backend": "deterministic"})
    result = block(
        [Mention(text="Delhi University", state="Delhi")],
        candidates(),
        config=config.blocking,
        lexicon=config.lexicon,
    )
    assert result.backend == "deterministic"


@pytest.mark.parametrize(
    "removed",
    [{"allow_global_fallback": True}, {"fallback_all_candidates": True}],
)
def test_global_fallback_knobs_are_removed(removed: dict[str, bool]) -> None:
    with pytest.raises(ValidationError):
        BlockingConfig(**removed)
