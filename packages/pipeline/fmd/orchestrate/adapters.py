"""Registry source -> adapter instantiation (brief §8, §21).

``config/sources.yaml`` names an adapter; this module is the only place that
turns that name into an object. Adapters are imported lazily so a run without
the heavy crawl extra still fails per-source instead of failing to start.

A source whose adapter has no implementation yet (or whose optional dependency
is missing) raises :class:`AdapterUnavailable`. The orchestrator records that as
one source's error and keeps going: one unimplemented source must not abort the
crawl.
"""

from __future__ import annotations

import importlib
import inspect
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

# Implemented adapters. Keep alphabetical; discovery adapters (searxng,
# common_crawl) are not crawl sources and deliberately absent.
ADAPTER_CLASSES: dict[str, tuple[str, str]] = {
    "aishe": ("fmd.adapters.aishe", "AisheAdapter"),
    "fee_regulator": ("fmd.adapters.fee_regulator", "FeeRegulatorAdapter"),
    "health_university": ("fmd.adapters.health_university", "HealthUniversityAdapter"),
    "institution_site": ("fmd.adapters.institution_site", "InstitutionSiteAdapter"),
    "naac": ("fmd.adapters.naac", "NaacAdapter"),
    "nabh": ("fmd.adapters.nabh", "NabhAdapter"),
    "ncahp": ("fmd.adapters.ncahp", "NcahpAdapter"),
    "nirf": ("fmd.adapters.nirf", "NirfAdapter"),
    "pay_matrix": ("fmd.adapters.pay_matrix", "PayMatrixAdapter"),
    "state_council": ("fmd.adapters.state_council", "StateCouncilAdapter"),
    "state_counselling": ("fmd.adapters.state_counselling", "StateCounsellingAdapter"),
    "ugc": ("fmd.adapters.ugc", "UgcAdapter"),
}

AdapterFactory = Callable[[Any], Any]


class AdapterUnavailable(RuntimeError):
    """No usable implementation for the adapter name a source declares."""

    def __init__(self, adapter: str, reason: str) -> None:
        self.adapter = adapter
        self.reason = reason
        super().__init__(f"adapter {adapter!r} unavailable: {reason}")


def implemented_adapters() -> frozenset[str]:
    return frozenset(ADAPTER_CLASSES)


def _construct(
    cls: type,
    source: Any,
    *,
    ladder: Any,
    denylisted_domains: Iterable[str] | None,
) -> Any:
    """Pass only the keyword arguments this adapter actually declares."""
    try:
        signature = inspect.signature(cls)
        accepted = set(signature.parameters)
    except (TypeError, ValueError):  # pragma: no cover - builtins only
        accepted = {"source", "ladder", "denylisted_domains"}
    kwargs: dict[str, Any] = {}
    if "ladder" in accepted:
        kwargs["ladder"] = ladder
    if "denylisted_domains" in accepted and denylisted_domains is not None:
        kwargs["denylisted_domains"] = tuple(denylisted_domains)
    return cls(source, **kwargs)


def build_adapter(
    source: Any,
    *,
    ladder: Any = None,
    denylisted_domains: Iterable[str] | None = None,
    overrides: Mapping[str, Callable[[Any], Any]] | None = None,
) -> Any:
    """Instantiate the adapter for one registry source.

    ``overrides`` is the test/CLI seam: it maps an adapter name (or source id) to
    a factory, so an offline test never needs a real adapter.
    """
    adapter_name = getattr(source, "adapter", None)
    if not adapter_name:
        raise AdapterUnavailable(str(adapter_name), "source declares no adapter")
    if overrides:
        factory = overrides.get(getattr(source, "id", "")) or overrides.get(adapter_name)
        if factory is not None:
            return factory(source)
    entry = ADAPTER_CLASSES.get(str(adapter_name))
    if entry is None:
        raise AdapterUnavailable(str(adapter_name), "no implementation in this build")
    module_name, class_name = entry
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:  # optional crawl extra is absent
        raise AdapterUnavailable(
            str(adapter_name), f"missing optional dependency: {exc.name}"
        ) from exc
    cls = getattr(module, class_name)
    return _construct(
        cls,
        source,
        ladder=ladder,
        denylisted_domains=denylisted_domains,
    )


@dataclass(frozen=True)
class AdapterStream:
    """A source's ref stream plus what its adapter can persist across calls.

    ``iterator`` is consumed lazily by the crawler (incremental enqueue);
    ``resumable`` is true only when the adapter accepted both ``resume`` and
    ``checkpoint``, i.e. its enumeration state is durable per seed.
    """

    iterator: Iterator[Any]
    resumable: bool = False


def call_fetch(
    adapter: Any,
    *,
    domains: Iterable[str] | None = None,
    progress_sink: Callable[[str], None] | None = None,
    resume: Mapping[str, Any] | None = None,
    checkpoint: Callable[[str, dict[str, Any]], None] | None = None,
    domain_provider: Callable[[], Any] | None = None,
) -> AdapterStream:
    """Start ``adapter.fetch()``, supplying optional keywords only when declared.

    ``InstitutionSiteAdapter.fetch(domains=..., progress_sink=..., resume=...,
    checkpoint=..., domain_provider=...)`` is the one adapter that needs a
    target list, can stream live counters from inside a long crawl, can persist
    its per-seed walk state and can pull the next queued domain while its page
    budget still has room; every other adapter reads its targets from the
    registry and ignores those keywords. Mirrors the signature introspection
    used by :func:`_construct` so an adapter that does not declare a keyword is
    never handed it.

    The return is never materialised: a long adapter crawl must be consumable
    page by page, and the crawler enqueues each ref as it arrives.
    """
    fetch = adapter.fetch
    try:
        parameters = inspect.signature(fetch).parameters
    except (TypeError, ValueError):  # pragma: no cover - builtins only
        parameters = {}
    kwargs: dict[str, Any] = {}
    if "domains" in parameters:
        kwargs["domains"] = domains
    if "progress_sink" in parameters:
        kwargs["progress_sink"] = progress_sink
    resumable = "resume" in parameters and "checkpoint" in parameters
    if "resume" in parameters:
        kwargs["resume"] = resume or {}
    if "checkpoint" in parameters:
        kwargs["checkpoint"] = checkpoint
    if "domain_provider" in parameters:
        kwargs["domain_provider"] = domain_provider
    return AdapterStream(iterator=iter(fetch(**kwargs)), resumable=resumable)
