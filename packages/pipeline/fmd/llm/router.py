"""Provider-agnostic model router (brief §15).

* profiles and budgets come from ``config/models.yaml``;
* ``${ENV_VAR}`` interpolation happens at registry load;
* every actual call is audited through an :class:`LLMCallSink` (the DB repo);
* responses are cached by ``(purpose, prompt_sha256, input_sha256, model)``;
* a hard budget stop raises instead of silently overspending;
* no automatic fallbacks (invariant 11): a failed primary call surfaces
  its own reason to the caller, and a models config declaring any
  ``fallbacks`` entries is rejected at construction.

Tests use the ``mock`` replay provider only. Nothing here makes a network call
unless the configured provider is ``openai_compatible``.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, ValidationError

from fmd.config import Registry, get_registry
from fmd.config.models import ModelsConfig, Pricing, ProfileConfig
from fmd.db.repositories import LLMCallLog
from fmd.llm.doctor import doctor_report, profile_blockers, profile_remediation
from fmd.llm.providers import (
    BudgetExhausted,
    FixtureMissing,
    LLMError,
    NetworkOutage,
    ProfileUnresolved,
    Provider,
    ProviderError,
    ProviderResult,
    build_provider,
    json_instruction,
)
from fmd.net.policy import NetworkGuard
from fmd.obs.metrics import emit as metrics_emit

#: Consecutive transient failures after which the endpoint is treated as gone.
#: Two is too eager (one dropped packet), five wastes a minute on a dead link.
MAX_CONSECUTIVE_NETWORK_FAILURES = 3

#: Provider reasons that mean "the endpoint is unreachable", not "this
#: document is bad". A 5xx is host-specific and does not trip the run breaker.
OUTAGE_REASONS = frozenset(
    {
        "network_unavailable",
        "dns_failure",
        "timeout",
        "connect_timeout",
        "read_timeout",
        "write_timeout",
        "connection_error",
        "network_unreachable",
    }
)


class LLMCallSink(Protocol):
    def record(self, call: LLMCallLog) -> Any: ...


def prompt_hash(system: str, user: str) -> str:
    """Stable hash of the exact prompt text (system and user are both covered)."""
    hasher = hashlib.sha256()
    hasher.update(system.encode("utf-8"))
    hasher.update(b"\x00")
    hasher.update(user.encode("utf-8"))
    return hasher.hexdigest()


def input_hash(input_ref: str) -> str:
    return hashlib.sha256(input_ref.encode("utf-8")).hexdigest()


def _pricing_cost(pricing: Pricing | None, tokens_in: int | None, tokens_out: int | None) -> float:
    if pricing is None:
        return 0.0
    cost = (tokens_in or 0) / 1_000_000 * pricing.input_per_mtok + (
        tokens_out or 0
    ) / 1_000_000 * pricing.output_per_mtok
    return round(cost, 6)


class ModelRouter:
    def __init__(
        self,
        models: ModelsConfig | None = None,
        *,
        registry: Registry | None = None,
        sink: LLMCallSink | None = None,
        daily_spent_usd: float = 0.0,
        providers: dict[str, Provider] | None = None,
    ) -> None:
        if models is None:
            models = (registry or get_registry()).models
        if models.fallbacks:
            raise LLMError(
                "config/models.yaml declares fallbacks, an automatic-fallback "
                "path forbidden by invariant 11. Delete the fallbacks entries: "
                "a failed primary call must surface its own reason instead of "
                "silently substituting another provider/model."
            )
        self.models = models
        self.sink = sink
        self.budgets = models.budgets
        #: One router is shared by every extraction worker thread (Extractor's
        #: bounded pool); cost accounting, the response cache and provider
        #: construction are the mutable state, so they are guarded.
        self._lock = threading.Lock()
        self._run_cost = 0.0
        self._daily_cost = daily_spent_usd
        # Cached results carry the EFFECTIVE profile + degraded reason they
        # were produced under, so a cache-hit audit records the same
        # effective guided-JSON state as the live call did (CR-41).
        self._cache: dict[
            tuple[str, str, str, str], tuple[ProviderResult, ProfileConfig, str | None]
        ] = {}
        self._provider_instances: dict[str, Provider] = dict(providers or {})
        # One breaker per router (i.e. per run). When the local server vanishes
        # mid-batch, remaining items fail immediately instead of each waiting
        # out a full read timeout; the caller keeps the claims it already saved.
        self.guard = NetworkGuard(threshold=MAX_CONSECUTIVE_NETWORK_FAILURES)
        self._network_failures = 0
        self._outage: str | None = None

    # ------------------------------------------------------------------ network
    def network_state(self) -> dict[str, Any]:
        """Expose the outage state so a run summary can report it honestly."""
        return {
            "outage": self._outage,
            "consecutive_failures": self._network_failures,
            "guard": self.guard.state(),
        }

    def _check_outage(self) -> None:
        with self._lock:
            outage = self._outage
        if outage is not None:
            raise NetworkOutage(outage)

    def _record_provider_failure(self, reason: str, exc: LLMError) -> None:
        if reason not in OUTAGE_REASONS:
            return
        with self._lock:
            self._network_failures += 1
            failures = self._network_failures
        if failures < MAX_CONSECUTIVE_NETWORK_FAILURES:
            return
        outage = (
            f"endpoint stopped answering after {failures} consecutive "
            f"transient failures (last: {reason}). Aborting the remaining batch; "
            "documents already persisted stay persisted and the rest are left "
            "unverified rather than reported as extracted."
        )
        with self._lock:
            self._outage = outage
        raise NetworkOutage(
            outage,
        ) from exc

    # ------------------------------------------------------------------ public API

    def call(
        self,
        purpose: str,
        schema: type[BaseModel],
        system: str,
        user: str,
        input_ref: str,
    ) -> BaseModel:
        """Call the configured profile and return a validated ``schema`` instance."""
        profile = self._profile(purpose)
        _provider_cfg, blockers = profile_blockers(self.models, profile)
        if blockers:
            message = profile_remediation(self.models, purpose)
            if profile.required:
                raise ProfileUnresolved(message)
            raise ProviderError(
                profile.degrade_reason or "profile_unavailable",
                message + ". This profile is optional; the run continues without it.",
            )

        p_hash = prompt_hash(system, user)
        i_hash = input_hash(input_ref)
        cache_key = (purpose, p_hash, i_hash, profile.model or "")
        cached_entry = self._cache.get(cache_key) if self.budgets.cache else None
        if cached_entry is not None:
            cached, effective_profile, degraded_reason = cached_entry
            self._audit(
                purpose=purpose,
                prompt_sha256=p_hash,
                model=cached.model,
                provider=cached.provider,
                profile=effective_profile,
                guided_json_declared=profile.guided_json,
                guided_json_degraded_reason=degraded_reason,
                schema=schema,
                input_ref=input_ref,
                result=cached,
                latency_ms=0,
                cost=0.0,
                cache_hit=True,
            )
            metrics_emit(
                "llm",
                purpose,
                device="cuda" if cached.provider == "local" else "cpu",
                model=cached.model,
                provider=cached.provider,
                duration_ms=0,
                tokens_in=cached.tokens_in,
                tokens_out=cached.tokens_out,
                cache_hit=True,
                input_ref=input_ref,
                status="ok",
            )
            return self._validate(schema, cached.content, purpose)

        provider_name = profile.provider
        self._check_outage()
        # One provider, one attempt (invariant 11): a primary failure
        # surfaces its own coded reason; there is no fallback substitution.
        try:
            if self._budget_exhausted():
                raise BudgetExhausted(self._budget_message(provider_name))
            provider = self._get_provider(provider_name)
            effective_profile, effective_system, degraded_reason = self._guided_profile(
                provider, profile, schema, system
            )
            started = time.perf_counter()
            result = provider.complete(
                model=profile.model,
                system=effective_system,
                user=user,
                schema=schema,
                profile=effective_profile,
                prompt_sha256=p_hash,
                purpose=purpose,
            )
            latency_ms = int((time.perf_counter() - started) * 1000)
            validated = self._validate(schema, result.content, purpose)
            self._network_failures = 0
            _emit_llm_metric(
                purpose,
                model=result.model,
                provider=provider_name,
                latency_ms=latency_ms,
                tokens_in=result.tokens_in,
                tokens_out=result.tokens_out,
                input_ref=input_ref,
            )
            cost = _pricing_cost(profile.pricing, result.tokens_in, result.tokens_out)
            with self._lock:
                self._run_cost += cost
                self._daily_cost += cost
                self._cache[cache_key] = (result, effective_profile, degraded_reason)
            self._audit(
                purpose=purpose,
                prompt_sha256=p_hash,
                model=result.model,
                provider=provider_name,
                profile=effective_profile,
                guided_json_declared=profile.guided_json,
                guided_json_degraded_reason=degraded_reason,
                schema=schema,
                input_ref=input_ref,
                result=result,
                latency_ms=latency_ms,
                cost=cost,
                cache_hit=False,
            )
            return validated
        except NetworkOutage:
            raise
        except (ProviderError, BudgetExhausted, FixtureMissing) as exc:
            self._record_provider_failure(_reason(exc), exc)
            raise

    def ping(self) -> list[dict[str, Any]]:
        """Report profile resolution without printing secrets.

        Kept for compatibility; ``fmd llm doctor`` is the richer surface.
        """
        report: list[dict[str, Any]] = []
        for row in self.doctor()["profiles"]:
            provider = self.models.providers.get(row["provider"])
            fixtures = self._fixtures_dir(row["profile"], provider)
            report.append(
                {
                    "profile": row["profile"],
                    "provider": row["provider"],
                    "kind": row["kind"],
                    "model": row["model"],
                    "resolved": row["usable"],
                    "key_present": None if row["kind"] == "replay" else row["key_present"],
                    "base_url": row["base_url"],
                    "fixtures_dir": str(fixtures) if fixtures is not None else None,
                    "reason": None if row["usable"] else "; ".join(row["blockers"]),
                    "remediation": row["remediation"],
                    "guided_json_expected": row["guided_json_expected"],
                    "required": row["required"],
                }
            )
        return report

    # ------------------------------------------------------------------ internals

    def _profile(self, purpose: str) -> ProfileConfig:
        if purpose in self.models.profiles:
            return self.models.profiles[purpose]
        routed = self._routed_purpose(purpose)
        if routed is not None and routed in self.models.profiles:
            return self.models.profiles[routed]
        raise ProfileUnresolved(
            f"unknown model purpose {purpose!r}. Configured profiles: "
            + ", ".join(sorted(self.models.profiles))
        )

    def _routed_purpose(self, purpose: str) -> str | None:
        """Resolve a purpose-only ``routing_rules`` entry to a profile name.

        A rule is honoured only when its condition is exactly ``{purpose: X}``:
        rules that also depend on document properties (``doc_kind``,
        ``pages_gt``) cannot be evaluated from a purpose alone, so they are left
        for the code path that knows the document. A dedicated profile with the
        requested name always wins over a routing rule.
        """
        for rule in self.models.routing_rules:
            condition = rule.get("if")
            target = rule.get("use")
            if not isinstance(condition, dict) or not target:
                continue
            if condition.get("purpose") != purpose:
                continue
            if any(key != "purpose" for key in condition):
                continue
            return str(target)
        return None

    def _get_provider(self, name: str) -> Provider:
        with self._lock:
            if name in self._provider_instances:
                return self._provider_instances[name]
            config = self.models.providers.get(name)
            if config is None:
                raise ProviderError(
                    "unresolved_provider",
                    f"provider {name!r} is not declared in models.yaml",
                )
            instance = build_provider(name, config, guard=self.guard)
            self._provider_instances[name] = instance
            return instance

    def _guided_profile(
        self,
        provider: Provider,
        profile: ProfileConfig,
        schema: type[BaseModel],
        system: str,
    ) -> tuple[ProfileConfig, str, str | None]:
        """Degrade guided JSON to JSON-instruct + validation when unsupported.

        Returns ``(effective_profile, system, degraded_reason)``. The reason
        is set only when the profile DECLARED guided JSON but the provider
        cannot honour it — that is the degradation CR-41 requires the audit
        trail to record (effective mode + reason, never the declared value
        alone). Replay providers keep the original prompt so fixture hashes
        stay stable.
        """
        if provider.kind == "replay":
            return profile, system, None
        supports = bool(getattr(provider, "supports_guided_json", True)) and bool(
            getattr(getattr(provider, "config", None), "supports_guided_json", True)
        )
        if profile.guided_json and supports:
            return profile, system, None
        effective = profile.model_copy(update={"guided_json": False})
        degraded_reason = "provider_unsupported_guided_json" if profile.guided_json else None
        return effective, system + "\n\n" + json_instruction(schema), degraded_reason

    def doctor(self, *, live: bool = False, transport: Any | None = None) -> dict[str, Any]:
        """Per-profile diagnostics; secrets are never included."""
        return doctor_report(self.models, live=live, transport=transport)

    def _budget_exhausted(self) -> bool:
        if not self.budgets.hard_stop:
            return False
        with self._lock:
            run_cost, daily_cost = self._run_cost, self._daily_cost
        if self.budgets.per_run_usd > 0 and run_cost >= self.budgets.per_run_usd:
            return True
        return self.budgets.daily_usd > 0 and daily_cost >= self.budgets.daily_usd

    def _budget_message(self, provider_name: str) -> str:
        with self._lock:
            run_cost, daily_cost = self._run_cost, self._daily_cost
        return (
            f"hard budget stop before provider {provider_name!r}: run "
            f"${run_cost:.4f}/${self.budgets.per_run_usd:.2f}, day "
            f"${daily_cost:.4f}/${self.budgets.daily_usd:.2f}. No further calls will "
            "be made (config/models.yaml:budgets.hard_stop)."
        )

    def _validate(
        self, schema: type[BaseModel], content: dict[str, Any], purpose: str
    ) -> BaseModel:
        try:
            return schema.model_validate(content)
        except ValidationError as exc:
            raise ProviderError(
                "json_schema_violation",
                f"provider response for purpose {purpose!r} did not match {schema.__name__}: {exc}",
            ) from exc

    def _audit(
        self,
        *,
        purpose: str,
        prompt_sha256: str,
        model: str,
        provider: str,
        profile: ProfileConfig,
        guided_json_declared: bool,
        guided_json_degraded_reason: str | None,
        schema: type,
        input_ref: str,
        result: ProviderResult,
        latency_ms: int,
        cost: float,
        cache_hit: bool,
    ) -> None:
        """Audit one call under its EFFECTIVE profile (CR-41).

        ``profile`` is the effective profile the provider actually ran with,
        so ``guided_json`` records the effective mode; the declared value
        and the degradation reason travel beside it so a silent downgrade
        is visible in every row.
        """
        if self.sink is None:
            return
        self.sink.record(
            LLMCallLog(
                purpose=purpose,
                prompt_sha256=prompt_sha256,
                prompt_path=None,
                model=model,
                provider=provider,
                params={
                    "schema": schema.__name__,
                    "input_ref": input_ref,
                    "temperature": profile.temperature,
                    "guided_json": profile.guided_json,
                    "guided_json_declared": guided_json_declared,
                    "guided_json_degraded": guided_json_degraded_reason is not None,
                    "guided_json_degraded_reason": guided_json_degraded_reason,
                    "max_tokens": profile.max_tokens,
                },
                raw_response=result.raw,
                tokens_in=result.tokens_in,
                tokens_out=result.tokens_out,
                latency_ms=latency_ms,
                cost_usd=cost,
                cache_hit=cache_hit,
            )
        )

    def audit_failed_call(
        self,
        purpose: str,
        schema: type[BaseModel],
        system: str,
        user: str,
        input_ref: str,
        *,
        error: str,
    ) -> None:
        """Audit one failed routed call (verify-phase1 Fix 5).

        Provider errors raised before a result exists wrote no ``llm_calls``
        row, so repair attempts that failed were invisible in the audit
        trail (4 claims). The caller (the verifier's bundle/repair error
        path) records the attempt here: one row per failed attempt with
        the coded error in ``raw_response``, zero tokens, zero cost —
        written only when a sink is configured, never raising into the
        caller's error path.

        The row records the EFFECTIVE guided-JSON mode and degradation
        exactly as the success/cache paths do (CR-41): the effective
        profile is recomputed through ``_guided_profile`` for the profile's
        provider, so a degrading profile audits ``guided_json=False`` with
        ``guided_json_degraded_reason`` set — never the declared value
        dressed up as the mode that ran. Only when the provider itself
        cannot be resolved (no call was ever attempted) does the row fall
        back to the declared profile with no degradation claimed.
        """
        if self.sink is None:
            return
        try:
            profile = self._profile(purpose)
        except LLMError:
            return
        try:
            provider = self._get_provider(profile.provider)
            effective_profile, _effective_system, degraded_reason = self._guided_profile(
                provider, profile, schema, system
            )
        except LLMError:
            effective_profile, degraded_reason = profile, None
        self.sink.record(
            LLMCallLog(
                purpose=purpose,
                prompt_sha256=prompt_hash(system, user),
                prompt_path=None,
                model=profile.model or "",
                provider=profile.provider,
                params={
                    "schema": schema.__name__,
                    "input_ref": input_ref,
                    "temperature": effective_profile.temperature,
                    "guided_json": effective_profile.guided_json,
                    "guided_json_declared": profile.guided_json,
                    "guided_json_degraded": degraded_reason is not None,
                    "guided_json_degraded_reason": degraded_reason,
                    "max_tokens": effective_profile.max_tokens,
                    "error": error,
                },
                raw_response=json.dumps({"error": error}),
                tokens_in=0,
                tokens_out=0,
                latency_ms=0,
                cost_usd=0.0,
                cache_hit=False,
            )
        )

    def _fixtures_dir(self, profile_name: str, provider: Any) -> Path | None:
        if provider is None or not provider.fixtures_dir:
            return None
        from fmd.llm.providers import _resolve_fixtures_dir

        path = _resolve_fixtures_dir(provider.fixtures_dir)
        return path if path.is_dir() else None


def _emit_llm_metric(
    purpose: str,
    *,
    model: str,
    provider: str,
    latency_ms: int,
    tokens_in: int | None,
    tokens_out: int | None,
    input_ref: str,
) -> None:
    """One compute-metrics record per live call (no-op when none is active).

    Throughput is derived from the provider's own usage numbers: decode tok/s
    needs the server's timing split, which the OpenAI-compatible payload does
    not expose, so ``total_tps`` is the honest (tokens / wall) figure and the
    prefill/decode fields stay None unless a provider reports them.
    """
    seconds = latency_ms / 1000.0
    total_tps: float | None = None
    if seconds > 0 and (tokens_in is not None or tokens_out is not None):
        total_tps = ((tokens_in or 0) + (tokens_out or 0)) / seconds
    metrics_emit(
        "llm",
        purpose,
        # The local 26B is GPU-resident (runbook §6); hosted/replay providers
        # bill no card of ours. This is what makes GPU-vs-CPU time honest.
        device="cuda" if provider == "local" else "cpu",
        model=model,
        provider=provider,
        duration_ms=latency_ms,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        total_tps=total_tps,
        input_ref=input_ref,
        status="ok",
    )


def _reason(exc: LLMError) -> str:
    if isinstance(exc, ProviderError):
        return exc.reason
    if isinstance(exc, BudgetExhausted):
        return "budget_exhausted"
    if isinstance(exc, FixtureMissing):
        return "fixture_missing"
    return "unknown"
