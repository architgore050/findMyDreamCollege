"""W10 batched-acquire config surface.

The `batch`/`cache` blocks decide how a ~1,000-page backlog is cut, so a typo
must fail config load rather than silently change batching. These tests pin the
loader rejections (found untested at intake of FMD-CLOUD-020).
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from fmd.acquire.parse_cache import PARSE_SCHEMA_VERSION
from fmd.config import ConfigError, load_registry


def _acquire(config_dir: Path) -> dict:
    return yaml.safe_load((config_dir / "acquire.yaml").read_text(encoding="utf-8"))


def _write(config_dir: Path, payload: dict) -> None:
    (config_dir / "acquire.yaml").write_text(
        yaml.safe_dump(payload, sort_keys=False), encoding="utf-8"
    )


def _batch(config_dir: Path) -> dict:
    payload = _acquire(config_dir)
    return payload["batch"]


def _load_error(config_dir: Path) -> str:
    with pytest.raises(ConfigError) as excinfo:
        load_registry(config_dir, env={})
    return str(excinfo.value)


def test_batch_and_cache_blocks_are_loaded(config_dir: Path) -> None:
    registry = load_registry(config_dir, env={})
    assert registry.acquire.batch is not None
    assert registry.acquire.batch.pages == 100
    assert registry.acquire.batch.device == "cuda"
    assert registry.acquire.batch.keep_server is False
    # Post-CUDA restart grace: server VRAM floor + bounded retry policy.
    assert registry.acquire.batch.server_min_free_vram_gib == 15.0
    assert registry.acquire.batch.restart_attempts == 3
    assert registry.acquire.batch.restart_grace_s == 60.0
    assert registry.acquire.batch.restart_probe_interval_s == 5.0
    assert registry.acquire.batch.restart_retry_delay_s == 5.0
    assert registry.acquire.batch.vram_residual_tolerance_gib == 0.1
    assert registry.acquire.cache is not None
    assert registry.acquire.cache.schema_version == PARSE_SCHEMA_VERSION


@pytest.mark.parametrize("pages", [0, -1, -100])
def test_batch_pages_must_be_positive(config_dir: Path, pages: int) -> None:
    payload = _acquire(config_dir)
    payload["batch"]["pages"] = pages
    _write(config_dir, payload)

    message = _load_error(config_dir)
    assert "batch.pages must be > 0" in message
    assert "acquire.yaml" in message


def test_batch_device_must_be_known(config_dir: Path) -> None:
    payload = _acquire(config_dir)
    payload["batch"]["device"] = "gpu"
    _write(config_dir, payload)

    message = _load_error(config_dir)
    assert "batch.device 'gpu' is outside the known set" in message
    assert "cpu/auto are rejected by invariant 11" in message


def test_batch_poll_timeout_must_be_positive(config_dir: Path) -> None:
    payload = _acquire(config_dir)
    payload["batch"]["poll_timeout_s"] = 0
    _write(config_dir, payload)

    assert "batch.poll_timeout_s must be > 0" in _load_error(config_dir)


@pytest.mark.parametrize(
    ("key", "value", "fragment"),
    [
        ("server_min_free_vram_gib", 0, "server_min_free_vram_gib must be > 0"),
        ("restart_attempts", 0, "restart_attempts must be >= 1"),
        ("restart_grace_s", -1, "restart_grace_s must be >= 0"),
        ("restart_probe_interval_s", 0, "restart_probe_interval_s must be > 0"),
        ("restart_retry_delay_s", -1, "restart_retry_delay_s must be >= 0"),
        ("vram_residual_tolerance_gib", -1, "vram_residual_tolerance_gib must be >= 0"),
    ],
)
def test_batch_restart_policy_is_validated(
    config_dir: Path, key: str, value: int, fragment: str
) -> None:
    payload = _acquire(config_dir)
    payload["batch"][key] = value
    _write(config_dir, payload)
    assert fragment in _load_error(config_dir)


def test_batch_restart_policy_can_be_env_overridden(config_dir: Path) -> None:
    registry = load_registry(config_dir, env={"FMD_SERVER_MIN_FREE_VRAM_GIB": "12.5"})
    assert registry.acquire.batch is not None
    assert registry.acquire.batch.server_min_free_vram_gib == 12.5


def test_batch_server_script_rejects_empty_string(config_dir: Path) -> None:
    payload = _acquire(config_dir)
    payload["batch"]["server_script"] = ""
    _write(config_dir, payload)

    message = _load_error(config_dir)
    assert "batch.server_script must be a path or unset" in message


def test_batch_unknown_key_is_rejected(config_dir: Path) -> None:
    payload = _acquire(config_dir)
    payload["batch"]["batch_pages"] = 100  # plausible typo for pages
    _write(config_dir, payload)

    message = _load_error(config_dir)
    assert "batch.batch_pages" in message
    assert "Extra inputs" in message


def test_batch_server_script_may_be_null(config_dir: Path) -> None:
    payload = _acquire(config_dir)
    payload["batch"]["server_script"] = None
    _write(config_dir, payload)

    registry = load_registry(config_dir, env={})
    assert registry.acquire.batch is not None
    assert registry.acquire.batch.server_script is None


def test_cache_schema_version_must_be_positive(config_dir: Path) -> None:
    payload = _acquire(config_dir)
    payload["cache"]["schema_version"] = 0
    _write(config_dir, payload)

    assert "cache.schema_version must be > 0" in _load_error(config_dir)


def test_cache_schema_version_must_match_the_code(config_dir: Path) -> None:
    payload = _acquire(config_dir)
    payload["cache"]["schema_version"] = PARSE_SCHEMA_VERSION + 1
    _write(config_dir, payload)

    message = _load_error(config_dir)
    assert "must equal fmd.acquire.parse_cache.PARSE_SCHEMA_VERSION" in message
    assert str(PARSE_SCHEMA_VERSION) in message


def test_batch_blocks_are_optional(config_dir: Path) -> None:
    payload = _acquire(config_dir)
    payload.pop("batch")
    payload.pop("cache")
    _write(config_dir, payload)

    registry = load_registry(config_dir, env={})
    assert registry.acquire.batch is None
    assert registry.acquire.cache is None


def test_batch_helper_reads_the_committed_block(config_dir: Path) -> None:
    # Guards the helpers above: a missing block would make every rejection test
    # pass for the wrong reason.
    assert _batch(config_dir)["pages"] == 100


def test_prefetch_documents_is_loaded_and_validated(config_dir: Path) -> None:
    """Wave v1-w4: the double-buffering knob is registry-driven like every
    sibling batch knob — default 4, 0 disables, negative rejected."""
    payload = _acquire(config_dir)
    assert payload["batch"]["prefetch_documents"] == 4

    payload["batch"]["prefetch_documents"] = 0
    (config_dir / "acquire.yaml").write_text(yaml.safe_dump(payload, sort_keys=False))
    registry = load_registry(config_dir, env={})
    assert registry.acquire.batch.prefetch_documents == 0

    payload["batch"]["prefetch_documents"] = -1
    (config_dir / "acquire.yaml").write_text(yaml.safe_dump(payload, sort_keys=False))
    assert "prefetch_documents" in _load_error(config_dir)


# ------------------------------------------------- slots + concurrency pools


def test_extract_slot_policy_is_loaded_and_validated(config_dir: Path) -> None:
    """The size-aware slot policy comes from models.yaml:extract.slots."""
    registry = load_registry(config_dir, env={})
    slots = registry.models.extract.slots
    assert slots.total_context == 65536  # FMD_MAX_MODEL_LEN default
    assert slots.max_slots == 2  # FMD_PARALLEL_SLOTS default (the served -np)
    assert slots.min_slots == 1

    models = yaml.safe_load((config_dir / "models.yaml").read_text(encoding="utf-8"))
    models["extract"]["slots"]["min_slots"] = 4  # > max_slots
    (config_dir / "models.yaml").write_text(
        yaml.safe_dump(models, sort_keys=False), encoding="utf-8"
    )
    message = _load_error(config_dir)
    assert "extract.slots.min_slots" in message


def test_extract_pools_are_loaded_and_validated(config_dir: Path) -> None:
    registry = load_registry(config_dir, env={})
    assert registry.models.extract is not None
    assert registry.models.extract.concurrency == 2
    assert registry.models.extract.window_concurrency == 2

    models = yaml.safe_load((config_dir / "models.yaml").read_text(encoding="utf-8"))
    models["extract"]["concurrency"] = 0
    (config_dir / "models.yaml").write_text(
        yaml.safe_dump(models, sort_keys=False), encoding="utf-8"
    )
    assert "extract.concurrency must be >= 1" in _load_error(config_dir)


def test_local_provider_slot_limit_follows_parallel_slots_env(config_dir: Path) -> None:
    """The client limiter and the server's -np read the SAME variable."""
    registry = load_registry(config_dir, env={})
    assert registry.models.providers["local"].max_concurrency == 2  # safe default
    registry = load_registry(config_dir, env={"FMD_PARALLEL_SLOTS": "4"})
    assert registry.models.providers["local"].max_concurrency == 4
