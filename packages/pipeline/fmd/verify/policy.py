"""Verifier policy, read from ``config/models.yaml:profiles.verify``.

No model id, window size, bundle size or price is hardcoded here. Missing
optional knobs fall back to conservative values so an older config still runs,
but a missing ``verify`` profile disables verification rather than inventing a
provider.

``policy_version`` (registry: ``profiles.verify.policy_version``) versions the
whole policy surface below. Bump it whenever any knob's value or meaning
changes (window, bundle size, caps, repair bound, prompt versions) so every
verification record can be reproduced against the exact policy that produced
it. ``v1`` is the first versioned policy: it names the behaviour that predates
the field (window 1200, bundle 8, one repair per claim).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from fmd.config.models import ModelsConfig

PROFILE = "verify"
DEFAULT_WINDOW_CHARS = 1200
DEFAULT_BUNDLE_FIELDS = 8
DEFAULT_MAX_CLAIMS = 10_000
DEFAULT_REPAIR_ATTEMPTS = 1
#: Interim progress cadence (verify-phase2 Fix 4): a verify-progress line
#: (log + parseable JSON counts) every this many decided claims, so a
#: multi-minute drain is never silent. ``0`` disables interim lines.
DEFAULT_PROGRESS_EVERY_CLAIMS = 50
#: First versioned verify policy; an older config without the key ran exactly
#: this policy (its knobs' defaults above), so it stamps ``v1`` honestly.
DEFAULT_POLICY_VERSION = "v1"


@dataclass(frozen=True)
class VerifyPolicy:
    window_chars: int = DEFAULT_WINDOW_CHARS
    bundle_fields: int = DEFAULT_BUNDLE_FIELDS
    max_claims_per_run: int = DEFAULT_MAX_CLAIMS
    max_usd_per_run: float = 0.0
    #: The configured verifier provider (``profiles.verify.provider``). Only a
    #: paid provider is bounded by ``max_usd_per_run``; see :attr:`usd_cap`.
    provider: str = "local"
    input_tokens_per_call: int = 0
    output_tokens_per_call: int = 0
    input_per_mtok: float = 0.0
    output_per_mtok: float = 0.0
    prompt_name: str = "verify"
    prompt_version: str | None = None
    #: Registry version of this policy surface; stamped on every verification
    #: record. Bump in ``config/models.yaml`` whenever a knob below changes.
    policy_version: str = DEFAULT_POLICY_VERSION
    #: Single-field repair calls allowed per claim after a contradicted /
    #: wrong_field verdict. ``0`` disables repair (the claim is rejected on
    #: the first verdict); the verifier loop never exceeds this bound.
    repair_attempts_per_claim: int = DEFAULT_REPAIR_ATTEMPTS
    #: Interim progress cadence in decided claims (``0`` = off); see
    #: ``DEFAULT_PROGRESS_EVERY_CLAIMS``. Loaded from
    #: ``profiles.verify.progress_every_claims`` when configured.
    progress_every_claims: int = DEFAULT_PROGRESS_EVERY_CLAIMS
    #: Re-verification sweep threshold (``profiles.verify``
    #: ``sweep_before_policy_version``; ``None`` = off, the default). When
    #: set, the standalone runner first resets live claims stamped with an
    #: older ``policy_version`` (or unstamped non-structured verdicts) to
    #: unverified — counted ``swept`` — then drains them through the normal
    #: verify queue. Structured-inventory claims are excluded (their new
    #: ``structured_version`` stamp opts in later, never by version guess).
    sweep_before_policy_version: str | None = None

    def __post_init__(self) -> None:
        if not str(self.policy_version).strip():
            raise ValueError("verify policy_version must be non-empty")
        if self.repair_attempts_per_claim < 0:
            raise ValueError("repair_attempts_per_claim must be >= 0")
        if self.progress_every_claims < 0:
            raise ValueError("progress_every_claims must be >= 0")
        if self.sweep_before_policy_version is not None and (
            policy_version_number(self.sweep_before_policy_version) is None
        ):
            raise ValueError(
                "verify sweep_before_policy_version must end in a version number"
                f" (e.g. 'v7'), got {self.sweep_before_policy_version!r}"
            )

    @classmethod
    def load(cls, models: ModelsConfig, profile: str = PROFILE) -> VerifyPolicy | None:
        """Return the policy, or ``None`` when verification is not configured."""
        configured = models.profiles.get(profile)
        if configured is None:
            return None
        data: dict[str, Any] = configured.model_dump()
        cost = data.get("cost_model") or {}
        pricing = data.get("pricing") or {}
        # ``0`` is a meaningful repair bound (no repairs), so it must not fall
        # through the ``or DEFAULT`` pattern the other knobs use.
        repair_attempts = data.get("repair_attempts_per_claim")
        progress_every = data.get("progress_every_claims")
        sweep_before = data.get("sweep_before_policy_version")
        return cls(
            sweep_before_policy_version=(
                str(sweep_before)
                if sweep_before is not None and str(sweep_before).strip()
                else None
            ),
            window_chars=int(data.get("window_chars") or DEFAULT_WINDOW_CHARS),
            bundle_fields=max(1, int(data.get("bundle_fields_per_call") or DEFAULT_BUNDLE_FIELDS)),
            max_claims_per_run=max(0, int(data.get("max_claims_per_run") or DEFAULT_MAX_CLAIMS)),
            max_usd_per_run=max(0.0, float(data.get("max_usd_per_run") or 0.0)),
            provider=str(data.get("provider") or "local"),
            input_tokens_per_call=int(cost.get("input_tokens_per_call") or 0),
            output_tokens_per_call=int(cost.get("output_tokens_per_call") or 0),
            input_per_mtok=float(pricing.get("input_per_mtok") or 0.0),
            output_per_mtok=float(pricing.get("output_per_mtok") or 0.0),
            prompt_name=str(data.get("prompt_name") or "verify"),
            prompt_version=data.get("prompt_version"),
            policy_version=str(data.get("policy_version") or DEFAULT_POLICY_VERSION),
            repair_attempts_per_claim=(
                DEFAULT_REPAIR_ATTEMPTS if repair_attempts is None else int(repair_attempts)
            ),
            progress_every_claims=(
                DEFAULT_PROGRESS_EVERY_CLAIMS
                if progress_every is None
                else max(0, int(progress_every))
            ),
        )

    @property
    def usd_cap(self) -> float:
        """The USD cap in force for this provider (0 = no cap).

        A local verifier costs nothing, so a configured USD cap must never stop
        it: the cap exists to bound a *paid* provider's spend. A paid provider
        keeps ``max_usd_per_run`` unchanged.
        """
        return 0.0 if self.provider == "local" else self.max_usd_per_run

    @property
    def cost_per_call(self) -> float:
        """Configured estimate for one bundled verifier call (USD)."""
        return (
            self.input_tokens_per_call / 1_000_000 * self.input_per_mtok
            + self.output_tokens_per_call / 1_000_000 * self.output_per_mtok
        )

    def estimated_cost(self, claims: int) -> float:
        """Configured estimate for ``claims`` claims, bundle-aware."""
        if claims <= 0:
            return 0.0
        return round(self.calls_for(claims) * self.cost_per_call, 8)

    def calls_for(self, claims: int) -> int:
        return math.ceil(claims / self.bundle_fields) if claims > 0 else 0


def policy_version_number(version: str | None) -> int | None:
    """The trailing integer of a policy version (``"v7"`` -> 7), or ``None``."""
    if not version:
        return None
    match = re.search(r"(\d+)\s*$", str(version).strip())
    return int(match.group(1)) if match else None


def cost_per_1k_claims(policy: VerifyPolicy) -> dict[str, Any]:
    """The numbers the run report quotes, all derived from config."""
    calls = policy.calls_for(1000)
    return {
        "claims": 1000,
        "bundle_fields_per_call": policy.bundle_fields,
        "calls": calls,
        "input_tokens": calls * policy.input_tokens_per_call,
        "output_tokens": calls * policy.output_tokens_per_call,
        "usd": round(calls * policy.cost_per_call, 8),
        "input_per_mtok": policy.input_per_mtok,
        "output_per_mtok": policy.output_per_mtok,
        "note": (
            "configured estimate; repairs add at most "
            f"{policy.repair_attempts_per_claim} call(s) per flagged claim and "
            "are charged against the same run cap"
        ),
    }
