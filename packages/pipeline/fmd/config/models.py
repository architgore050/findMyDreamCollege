"""Typed models for ``config/*.yaml``.

Every key declared in the registry must be a declared field on its model
(``extra="forbid"``): a typo or a dead key fails registry load instead of
silently landing in ``model_extra``. Cross-file checks live in
:mod:`fmd.config.loader`.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from fmd.er.config import ERConfig as ErConfig  # noqa: F401  (re-exported typed model)


class ConfigModel(BaseModel, Mapping[str, Any]):
    """Strict typed config block that also satisfies ``Mapping`` readers.

    Several consumers read registry blocks through ``.get()`` or ``isinstance(
    ..., Mapping)`` (``fmd.net.policy``, ``fmd.extract.chunking``,
    ``fmd.plan.gates``, ``fmd.acquire.rapidocr_backend``). Implementing Mapping
    lets every nested block stay strictly typed without changing those readers
    or silently dropping config values when a pydantic model fails a Mapping
    check.
    """

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    def __getitem__(self, key: str) -> Any:
        try:
            return getattr(self, key)
        except AttributeError as exc:
            raise KeyError(key) from exc

    def __iter__(self) -> Iterator[str]:
        return iter(self.model_dump())

    def __len__(self) -> int:
        return len(self.model_dump())


# --------------------------------------------------------------------------- countries


class Capabilities(ConfigModel):
    programme_inventory: bool | str | None = None
    regulator: bool | str | None = None
    recognition_chain: bool | str | None = None
    admissions_calendar: bool | str | None = None
    fee_disclosure: bool | str | None = None
    col_basket: bool | str | None = None
    licensure_gate: bool | str | None = None
    student_work_rights: bool | str | None = None
    outcome_data: bool | str | None = None


class StateEntry(ConfigModel):
    """One canonical state/UT of a country (the single state vocabulary)."""

    code: str
    name: str
    hindi: str


class Country(ConfigModel):
    name: str
    enabled: bool = False
    currency: str
    languages: list[str] = Field(default_factory=list)
    tier: str = "C"
    capabilities: Capabilities | None = None
    states: list[StateEntry] = Field(default_factory=list)


class CountriesConfig(ConfigModel):
    countries: dict[str, Country]

    @property
    def enabled(self) -> dict[str, Country]:
        return {code: c for code, c in self.countries.items() if c.enabled}


# --------------------------------------------------------------------------- sources

Trust = Literal["high", "medium", "low"]


class DiscoveryParams(ConfigModel):
    """Structured discovery parameters (registry data, never Python constants).

    ``domain_suffixes`` and ``pdf_url_patterns`` drive the Common Crawl URL-index
    sweep; ``query_templates`` drive SearXNG. Suffixes are bare eTLDs without a
    leading dot; PDF patterns are SQL ``LIKE`` patterns.

    The remaining fields are the per-source parameters adapters read instead of
    hardcoding URLs, query-parameter names or field lists (invariant 7). They are
    optional so a source only declares the block it needs.
    """

    index_glob: str | None = None
    domain_suffixes: list[str] = Field(default_factory=list)
    pdf_url_patterns: list[str] = Field(default_factory=list)
    query_templates: list[str] = Field(default_factory=list)

    # Listing / index pages and the API endpoints behind them.
    api_endpoint: str | None = None
    listing_urls: list[str] = Field(default_factory=list)
    listing_url: str | None = None
    ajax_url: str | None = None
    asset_url_template: str | None = None
    static_xlsx_url: str | None = None

    # UGC JSON XHR.
    unitype_param: str | None = None
    unitype_ids: list[int] = Field(default_factory=list)
    field_whitelist: list[str] = Field(default_factory=list)

    # Listing filters (regex). Anchors are kept only when both match.
    pdf_href_pattern: str | None = None
    link_text_pattern: str | None = None
    report_link_pattern: str | None = None
    date_pattern: str | None = None

    # Scope for ``extraction_family``: when set, the declared family applies
    # only to document URLs matching one of the patterns. A portal that
    # publishes many document kinds (counselling notices, fee orders,
    # schedules) declares the family only for the URLs that carry it; every
    # other document falls through to the planner's text detection. Empty
    # means the declaration applies to every document of the source.
    extraction_family_url_patterns: list[str] = Field(default_factory=list)

    # NABH admin-ajax request shape.
    action_hospitals: str | None = None
    action_states: str | None = None
    state_param: str | None = None
    page_param: str | None = None
    request_method: str | None = None
    states: list[str] = Field(default_factory=list)
    max_pages: int | None = None

    # Adapter-specific parameters (invariant 7: declared registry data, read by
    # fmd/adapters/*.py; no undeclared keys are permitted).
    document_role: dict[str, Any] | None = None
    structured_url_patterns: list[str] = Field(default_factory=list)
    inventory: dict[str, Any] | None = None
    evidence_url_patterns: list[str] = Field(default_factory=list)
    notification_href_pattern: str | None = None
    rules_href_pattern: str | None = None
    notification_date_pattern: str | None = None
    require_ncahp_host: bool = False
    ncahp_host_suffix: str | None = None
    statutory_host_suffixes: list[str] = Field(default_factory=list)
    state_token_strip: list[str] = Field(default_factory=list)
    council_sites: list[Any] = Field(default_factory=list)
    college_pattern: str | None = None
    college_list: dict[str, Any] | None = None
    document_text_pattern: str | None = None
    js_shell_markers: list[str] = Field(default_factory=list)
    js_shell_min_anchors: int | None = None
    navigate_pattern: str | None = None
    per_domain: dict[str, Any] | None = None
    extraction_family: str | None = None
    primary_anchor_pattern: str | None = None
    exclude_anchor_pattern: str | None = None
    sc_number_pattern: str | None = None
    max_documents: int | None = None
    backfill: bool = False
    naac_directory: dict[str, Any] | None = None
    year_pattern: str | None = None
    category_pattern: str | None = None
    pdf_category_pattern: str | None = None
    state_filter_supported: bool = False
    dedupe: dict[str, Any] | None = None
    order_href_pattern: str | None = None
    order_text_pattern: str | None = None
    assume_scanned: bool = False
    scan_hint_pattern: str | None = None
    form_markers: list[str] = Field(default_factory=list)
    portals: list[Any] = Field(default_factory=list)
    document_url: str | None = None
    domains: list[str] = Field(default_factory=list)
    max_depth: int | None = None
    max_pages_per_domain: int | None = None
    pages_per_cycle: int | None = None
    max_page_attempts: int | None = None
    max_domain_attempts: int | None = None
    domain_retry_cooldown_hours: int | None = None
    recrawl_after_days: int | None = None
    caps_version: str | None = None
    yield_check_after: int | None = None
    min_yield_percent: int | None = None
    document_extensions: list[str] = Field(default_factory=list)
    page_extensions: list[str] = Field(default_factory=list)
    document_filename_patterns: list[str] = Field(default_factory=list)
    anchor_patterns: list[str] = Field(default_factory=list)
    navigate_patterns: list[str] = Field(default_factory=list)
    skip_patterns: list[str] = Field(default_factory=list)
    deprioritise_patterns: list[str] = Field(default_factory=list)
    link_weights: dict[str, Any] = Field(default_factory=dict)
    evidence_types: dict[str, Any] = Field(default_factory=dict)
    evidence_type_weights: dict[str, float] = Field(default_factory=dict)
    targeting: dict[str, Any] | None = None
    programme_mapping: dict[str, Any] | None = None

    # AISHE is disabled until a human confirms the static asset path.
    verified: bool = False

    @field_validator("domain_suffixes")
    @classmethod
    def _normalise_suffixes(cls, values: list[str]) -> list[str]:
        normalised: list[str] = []
        for value in values:
            suffix = value.strip().lower().lstrip(".")
            if not suffix:
                raise ValueError("domain suffix must not be blank")
            if "/" in suffix or ":" in suffix:
                raise ValueError(f"domain suffix {value!r} must be a bare eTLD, not a host")
            normalised.append(suffix)
        return normalised

    @field_validator("pdf_url_patterns", "query_templates")
    @classmethod
    def _non_blank(cls, values: list[str]) -> list[str]:
        for value in values:
            if not value.strip():
                raise ValueError("must not contain a blank entry")
        return values

    @field_validator("extraction_family_url_patterns")
    @classmethod
    def _valid_family_url_patterns(cls, values: list[str]) -> list[str]:
        for value in values:
            if not value.strip():
                raise ValueError("must not contain a blank pattern")
            try:
                re.compile(value)
            except re.error as exc:
                raise ValueError(f"invalid extraction_family_url_pattern {value!r}: {exc}") from exc
        return values


# Params each discovery adapter needs before it can run. A discovery source
# missing them is a config error, not a silent empty crawl.
DISCOVERY_PARAMS_REQUIRED: dict[str, tuple[str, ...]] = {
    "common_crawl": ("index_glob", "domain_suffixes", "pdf_url_patterns"),
    "searxng": ("query_templates",),
}


class Source(ConfigModel):
    id: str
    name: str
    base_url: str | None = None
    kind: str
    format: str
    cadence_days: int = Field(gt=0)
    trust: Trust
    adapter: str | None = None
    enabled: bool = False
    notes: str | None = None
    requires_manual_review: bool = False
    seeds: list[str] = Field(default_factory=list)
    params: DiscoveryParams | None = None

    # Audit fields for source-level traps (spec §3, §4).
    pii_fields: list[str] = Field(default_factory=list)
    verify_first: bool = False
    abstain: bool = False
    scanned: bool = False
    level: int | None = None

    @field_validator("id", "name", "kind", "format", "adapter")
    @classmethod
    def _not_blank(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("must not be blank")
        return value

    @field_validator("pii_fields")
    @classmethod
    def _pii_fields_not_blank(cls, values: list[str]) -> list[str]:
        if any(not value.strip() for value in values):
            raise ValueError("must not contain a blank field name")
        return values


class DenylistedDomain(ConfigModel):
    """A host that must never originate a recognition claim (spec §4.2.2)."""

    domain: str
    reason: str

    @field_validator("domain", "reason")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be blank")
        return value.strip().lower() if value is not None else value


class SourceExclusion(ConfigModel):
    id: str
    name: str
    reason: str


class CrawlClaimPolicy(ConfigModel):
    """How a bounded drain rotates claim attempts across sources (sources.yaml → crawl).

    Discovery is durable, so a fresh frontier can hold thousands of rows from
    one bulk source. Claims are rotated one source at a time: every source with
    due work gets a turn before any source gets a second one, and a source that
    runs out releases its turns to the others (max-min fair online).
    ``claim_min_share`` is how many rows one source may take per turn.
    """

    claim_min_share: int = Field(default=1, ge=1)


class UrlPriorityConfig(ConfigModel):
    """Ordering hint for a crawl URL (sources.yaml → url_priority).

    The per-cycle crawl budget is bounded, so the order in which queued URLs
    are claimed decides the yield. ``high_tokens`` are path fragments that mark
    programme-bearing pages (admission, seat matrix, syllabus, fee, …);
    ``low_tokens`` mark known non-evidence pages (hostel rules, grievances,
    tenders, pension notices, …). Tokens match whole path words, never a
    fragment inside one: ``fee`` does not cover ``feedback``, and variants are
    registry data (``seat`` and ``seats`` are both listed). A URL matching both
    bands sums them (mixed signal → neutral). Every value is registry data;
    nothing about a host is hardcoded.
    """

    high_weight: int = 0
    low_weight: int = 0
    high_tokens: list[str] = Field(default_factory=list)
    low_tokens: list[str] = Field(default_factory=list)

    @field_validator("high_tokens", "low_tokens")
    @classmethod
    def _non_blank_tokens(cls, values: list[str]) -> list[str]:
        for value in values:
            if not value.strip():
                raise ValueError("url_priority tokens must not be blank")
        return values


class SourcesConfig(ConfigModel):
    sources: list[Source] = Field(default_factory=list)
    exclusions: list[SourceExclusion] = Field(default_factory=list)
    denylisted_domains: list[DenylistedDomain] = Field(default_factory=list)
    #: Regexes for discovered URLs that must never be planned (placeholders and
    #: dated stale paths). Registry data, not code (invariant 7).
    url_reject_patterns: list[str] = Field(default_factory=list)
    #: Ordering hint for crawl work (shared by the frontier and the
    #: institution-site BFS). Registry data, not code (invariant 7).
    url_priority: UrlPriorityConfig = Field(default_factory=UrlPriorityConfig)
    #: Claim rotation across sources (see :class:`CrawlClaimPolicy`).
    crawl: CrawlClaimPolicy = Field(default_factory=CrawlClaimPolicy)

    @field_validator("url_reject_patterns")
    @classmethod
    def _valid_reject_patterns(cls, values: list[str]) -> list[str]:
        for value in values:
            try:
                re.compile(value)
            except re.error as exc:
                raise ValueError(f"invalid url_reject_pattern {value!r}: {exc}") from exc
        return values

    @property
    def enabled(self) -> list[Source]:
        return [s for s in self.sources if s.enabled]

    def by_id(self, source_id: str) -> Source | None:
        return next((s for s in self.sources if s.id == source_id), None)

    def denied_domains(self) -> list[str]:
        return [entry.domain for entry in self.denylisted_domains]


# --------------------------------------------------------------------------- weights


class EvidenceTier(ConfigModel):
    min_sources: int
    min_claims: int
    max_modelled_share: float


class FilterPolicy(ConfigModel):
    #: Owner decision pending (docs/05-gaps): currently loaded but not enforced.
    unknown_blocks_ranking: bool = False
    stale_exam_window_ttl_days: int = 3


class SalaryRules(ConfigModel):
    min_n_for_empirical_quantile: int = 10
    unknown_sigma_prior_by_sector: dict[str, float] = Field(default_factory=dict)
    widen_interval_when_n_lt: int = 30


class InsightsRules(ConfigModel):
    method: str = "greedy_max_coverage"
    max_insights: int = 5
    require_predicate_diversity: bool = True
    always_include: list[str] = Field(default_factory=list)
    min_marginal_gain: float = 0.0


class WeightsConfig(ConfigModel):
    weights_version: str
    scorer_version: str
    weights: dict[str, float]
    min_claims_for_score: int = 1
    min_claims_for_confidence: int = 1
    min_components_for_composite: int = 2
    single_claim_interval_half_width: float = 25.0
    evidence_tiers: dict[str, EvidenceTier]
    transforms: dict[str, Any] = Field(default_factory=dict)
    filters: list[str]
    filter_policy: FilterPolicy
    #: Multiplicative per-flag confidence penalties (0 <= w < 1).
    confidence_penalties: dict[str, float] = Field(default_factory=dict)
    salary: SalaryRules = Field(default_factory=SalaryRules)
    insights: InsightsRules = Field(default_factory=InsightsRules)


# --------------------------------------------------------------------------- predicates

PREDICATE_UNIT_KINDS = frozenset(
    {
        "money",
        "currency",
        "count",
        "hours",
        "months",
        "years",
        "percent",
        "ratio",
        "grade",
        "boolean",
        "date",
        "text",
    }
)

PREDICATE_SCORING_KINDS = frozenset(
    {
        "percent",
        "presence",
        "transform",
        "saturating",
        "decay",
        "cutoff_margin",
        "eligibility_margin",
        "cost_band",
    }
)


class PredicateScoring(ConfigModel):
    """How one predicate becomes a 0..100 component.

    The parameters are registry data, never inferred from the claim value.
    """

    kind: str
    transform: str | None = None
    scale: float = 1.0
    factor: float = 1.0

    @field_validator("kind")
    @classmethod
    def _known_kind(cls, value: str) -> str:
        if value not in PREDICATE_SCORING_KINDS:
            raise ValueError(
                f"unknown scoring kind {value!r}; known kinds: "
                + ", ".join(sorted(PREDICATE_SCORING_KINDS))
            )
        return value

    @field_validator("scale")
    @classmethod
    def _positive_scale(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("scale must be > 0")
        return value


class PredicateRule(ConfigModel):
    """One row of ``config/predicates.yaml``."""

    component: str | None = None
    label: str | None = None
    unit_kind: str | None = None
    requires_denominator: bool = False
    requires_period: bool = False
    scoring: PredicateScoring | None = None
    notes: str | None = None
    description: str | None = None
    #: True when the predicate carries an aggregate/document-stated total: the
    #: verifier then requires aggregate wording in the quote or its context.
    aggregate: bool = False
    #: Regexes that disqualify a quote for this predicate regardless of the
    #: model's verdict (a known scope confusion such as batch strength in an
    #: eligible-count slot). Data, not a Python branch per predicate.
    reject_patterns: list[str] = Field(default_factory=list)
    #: Regexes of which at least one must appear in the quote or its row /
    #: column label: the field's own scope wording (e.g. "eligible" for an
    #: eligible count). A count the source never calls eligible is not an
    #: eligible count, whatever the model says.
    scope_terms: list[str] = Field(default_factory=list)
    #: Regexes the claim VALUE itself must fully match (one of them) after
    #: normalisation (casefold, hyphen/underscore folded to a space,
    #: whitespace collapsed): the predicate's canonical value vocabulary
    #: (``exam.scope``: national/state/university-level/district…). A value
    #: outside the vocabulary (an institution name quoted as a scope)
    #: rejects coded on both the extract guard and the verifier guard.
    value_terms: list[str] = Field(default_factory=list)
    #: Predicates that describe a neighbouring fact of the same document and
    #: are therefore easy to confuse with this one (an exam's name vs its
    #: scope/state/cycle). The verifier uses the group to tell "the quote is
    #: another field's fact" apart from "the quote is no fact at all": a repair
    #: may only move a value into a declared overlap, and only when that
    #: sibling's schema accepts the value and the quote still resolves.
    overlaps_with: list[str] = Field(default_factory=list)

    @field_validator("unit_kind")
    @classmethod
    def _known_unit_kind(cls, value: str | None) -> str | None:
        if value is not None and value not in PREDICATE_UNIT_KINDS:
            raise ValueError(
                f"unknown unit_kind {value!r}; known kinds: "
                + ", ".join(sorted(PREDICATE_UNIT_KINDS))
            )
        return value


class PredicatesConfig(ConfigModel):
    """Typed view of the ninth registry file, ``config/predicates.yaml``."""

    version: str
    predicates: dict[str, PredicateRule]
    aliases: dict[str, str] = Field(default_factory=dict)

    @field_validator("version")
    @classmethod
    def _version_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("version must be non-empty")
        return value


# ------------------------------------------------------------------------ programmes


class ProgrammeDefinition(ConfigModel):
    """The conceptual target-field definition the classifier receives.

    Deliberately prose + domain list, never a name list: this is the authority
    the semantic tier judges against (14 §B2). ``version`` is part of the
    semantic cache key, so editing the definition invalidates cached decisions.
    """

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    version: str
    target_field: str
    statement: str
    domains: list[str] = Field(default_factory=list)

    @field_validator("version", "target_field", "statement")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must be non-empty")
        return value


class ProgrammeClassifierConfig(ConfigModel):
    """Tier-2 semantic classifier settings (router purpose, batching, attempts)."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    purpose: str
    prompt_version: str
    bundle_size: int = 20
    #: Model calls allowed per programme name before the decision is terminal
    #: `uncertain` for a human. Attempts only grow when the cache key changes
    #: (definition or prompt version), i.e. on a justified re-ask.
    max_attempts: int = 3

    @field_validator("purpose", "prompt_version")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must be non-empty")
        return value

    @field_validator("bundle_size", "max_attempts")
    @classmethod
    def _positive(cls, value: int) -> int:
        if value < 1:
            raise ValueError("must be >= 1")
        return value


class CountryTaxonomy(ConfigModel):
    """One country's Tier-1 rule block.

    Patterns are regexes matched case-insensitively against the normalised
    programme name. ``exclude`` beats ``include``. An empty block is a valid
    stub: it declares the country and defers every name to the semantic tier.
    """

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    include_patterns: list[str] = Field(default_factory=list)
    exclude_patterns: list[str] = Field(default_factory=list)
    aliases: list[dict[str, Any]] = Field(default_factory=list)

    @field_validator("include_patterns", "exclude_patterns")
    @classmethod
    def _declared_patterns_are_safe(cls, values: list[str]) -> list[str]:
        """Reject empty declared lists and patterns that admit everything.

        An *absent* key (an empty country stub) is valid and keeps its default
        empty list; only a key the file actually declares is checked. A pattern
        that matches both the empty string and ``MBBS`` is a typo in the
        taxonomy (``.*``, ``^.*$``) and would silently admit every programme,
        so it is a config error rather than a rule.
        """
        if not values:
            raise ValueError(
                "must not be empty when declared; omit the key for an empty country "
                "stub (e.g. `AU: {}`)"
            )
        for pattern in values:
            try:
                compiled = re.compile(pattern, re.IGNORECASE)
            except re.error:
                # The loader reports invalid regexes with the country key.
                continue
            if compiled.search("") and compiled.search("MBBS"):
                raise ValueError(
                    f"catch-all pattern {pattern!r} matches every name (including an "
                    "empty string and 'MBBS'); write an explicit rule instead"
                )
        return values


class ProgrammesConfig(ConfigModel):
    """Typed view of the tenth registry file, ``config/programmes.yaml``."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    version: str
    definition: ProgrammeDefinition
    classifier: ProgrammeClassifierConfig
    countries: dict[str, CountryTaxonomy]
    default: CountryTaxonomy

    @field_validator("version")
    @classmethod
    def _version_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("version must be non-empty")
        return value

    def taxonomy_for(self, country: str | None) -> tuple[CountryTaxonomy, bool]:
        """The rule block for ``country`` plus whether it fell back to default.

        A declared key (even an empty stub) returns its own block; an unknown
        code or a NULL country returns ``default`` and reports the fallback so
        the decision can carry the ``country_taxonomy_missing`` flag.
        """
        if country and (taxonomy := self.countries.get(country.strip().upper())) is not None:
            return taxonomy, False
        return self.default, True


# --------------------------------------------------------------------------- models


class ProviderConfig(ConfigModel):
    kind: Literal["openai_compatible", "anthropic", "gemini", "replay"]
    base_url: str | None = None
    api_key: str | None = None
    model: str | None = None
    model_env: str | None = None
    fixtures_dir: str | None = None
    #: Concurrent in-flight requests this provider's endpoint accepts. The
    #: local llama-server exposes ``FMD_PARALLEL_SLOTS`` slots (-np), so the
    #: client limiter must allow the same number; 1 keeps the historical
    #: one-request-at-a-time behaviour.
    max_concurrency: int = 1

    # Self-documenting diagnostics. ``fmd llm doctor`` names these exact
    # variables instead of guessing which ``${...}`` produced a value.
    base_url_env: str | None = None
    api_key_env: str | None = None
    requires_api_key: bool = False
    supports_guided_json: bool = True
    base_url_example: str | None = None


class Pricing(ConfigModel):
    """Optional per-million-token pricing.

    ``config/models.yaml`` does not publish prices (v1 forbids paid APIs), so
    absent pricing means cost 0.0. The budget code still runs and is exercised
    with explicit pricing in tests.
    """

    input_per_mtok: float = 0.0
    output_per_mtok: float = 0.0


class ProfileConfig(ConfigModel):
    provider: str
    model: str | None = None
    temperature: float = 0.0
    guided_json: bool = False
    max_tokens: int = 4096
    pricing: Pricing | None = None

    # Diagnostics: the env vars this profile resolves from, and whether a
    # missing/broken profile blocks a run or degrades to ``degrade_reason``.
    provider_env: str | None = None
    model_env: str | None = None
    model_example: str | None = None
    required: bool = True
    degrade_reason: str | None = None

    # Served-context ceiling and embedder tuning (declared so a typo fails load;
    # consumed by fmd.extract.chunking and fmd.llm.embeddings).
    context_tokens: int | None = None
    dim: int | None = None
    batch_size: int | None = None
    device: str | None = None

    # Verify-policy knobs (consumed by fmd.verify.policy.VerifyPolicy).
    prompt_name: str | None = None
    prompt_version: str | None = None
    policy_version: str | None = None
    window_chars: int | None = None
    bundle_fields_per_call: int | None = None
    max_claims_per_run: int | None = None
    max_usd_per_run: float | None = None
    repair_attempts_per_claim: int | None = None
    sweep_before_policy_version: str | None = None
    progress_every_claims: int | None = None
    cost_model: dict[str, Any] | None = None

    @property
    def resolved(self) -> bool:
        return bool(self.model)


class BudgetsConfig(ConfigModel):
    daily_usd: float = 0.0
    per_run_usd: float = 0.0
    hard_stop: bool = True
    cache: bool = True

    @field_validator("daily_usd", "per_run_usd")
    @classmethod
    def _non_negative(cls, value: float) -> float:
        if value < 0:
            raise ValueError("budget must be >= 0")
        return value


class FallbackRule(ConfigModel):
    from_provider: str = Field(alias="from")
    to_provider: str = Field(alias="to")
    on: list[str] = Field(default_factory=list)


class ExtractSlotsConfig(ConfigModel):
    """Size-aware slot scheduling (models.yaml ``extract.slots``).

    ``total_context`` is the server's ``-c`` - a TOTAL shared by the slots -
    ``max_slots`` the normal parallelism (the served ``-np``) and ``min_slots``
    the floor a large document may reduce to. The size thresholds are derived,
    not separate knobs: a document is *small* when its prompt fits
    ``total_context / max_slots``, *large* when it needs fewer slots, and
    *oversized* when even ``total_context / min_slots`` cannot hold it (the
    chunking path then processes it part by part).
    """

    total_context: int = 65536
    max_slots: int = 2
    min_slots: int = 1


class ExtractConcurrencyConfig(ConfigModel):
    """Bounded extraction pools (models.yaml ``extract``).

    ``concurrency`` is the document pool: how many documents are extracted at
    once against the server's slot count. ``window_concurrency`` is the chunk
    window prefetch inside one document. Both are deliberately bounded: the
    server has a fixed number of slots and queueing past it buys nothing.
    ``slots`` drives the size-aware scheduler that decides how many slots the
    server should serve for each document group.
    """

    concurrency: int = 1
    window_concurrency: int = 1
    slots: ExtractSlotsConfig = Field(default_factory=ExtractSlotsConfig)


class ChunkingWindowConfig(ConfigModel):
    strategy: str = "structural"
    max_window_chars: int | None = None


class ChunkingDedupeConfig(ConfigModel):
    similarity: float = 0.95


class ChunkingConfig(ConfigModel):
    """Window sizing and dedupe for long documents (models.yaml ``chunking``)."""

    enabled: bool = True
    chars_per_token: float = 2.0
    tokenizer: str = "auto"
    tokenizer_model: str | None = None
    tokenizer_lib: str | None = None
    prompt_headroom_tokens: int = 4096
    output_tokens: int | None = None
    overlap_tokens: int = 1024
    min_window_chars: int = 2000
    max_windows_per_document: int = 24
    window: ChunkingWindowConfig = Field(default_factory=ChunkingWindowConfig)
    dedupe: ChunkingDedupeConfig = Field(default_factory=ChunkingDedupeConfig)
    max_window_splits: int = 2
    context_tokens: int | None = None
    max_window_chars: int | None = None
    window_strategy: str | None = None
    dedupe_similarity: float | None = None


class ModelsConfig(ConfigModel):
    providers: dict[str, ProviderConfig]
    profiles: dict[str, ProfileConfig]
    budgets: BudgetsConfig
    routing_rules: list[dict[str, Any]] = Field(default_factory=list)
    fallbacks: list[FallbackRule] = Field(default_factory=list)
    #: Extraction pool sizes. Absent => serial (1), the pre-concurrency path.
    extract: ExtractConcurrencyConfig | None = None
    chunking: ChunkingConfig | None = None


# --------------------------------------------------------------------------- acquisition

AcquireGranularity = Literal["glyph", "span", "block"]


class AcquireTierThresholds(ConfigModel):
    """Routing thresholds for the acquisition tiers. No Python defaults."""

    text_min_chars_per_page: int
    table_min_rows: int
    table_min_numeric_columns: int
    devanagari_forces_t2: bool
    devanagari_min_chars: int
    devanagari_min_share: float
    #: Legacy-font Hindi (Kruti Dev / Chanakya) has no Devanagari codepoints in
    #: the text layer, so it needs its own routing switch and evidence floor.
    legacy_indic_forces_t2: bool
    legacy_indic_min_score: int
    #: Pre-OCR legacy-font probe: park a legacy-font-only text layer before
    #: full conversion (same ``legacy_font_undecodable`` reason).
    #: ``min_score`` is the fingerprint needed to park (routing uses the lower
    #: floor), ``min_legacy_share`` the legacy-font character share needed,
    #: ``min_unicode_share`` how much of the text Unicode fonts must render for
    #: a "mixed" verdict, and ``legacy_font_families`` the known legacy Indic
    #: families (a Type1 legacy font has no cmap to reason about).
    legacy_font_probe: bool
    legacy_font_probe_min_score: int
    legacy_font_probe_min_legacy_share: float
    legacy_font_probe_min_unicode_share: float
    legacy_font_families: list[str]
    #: Pre-OCR decode sample: when the probe is inconclusive but the text layer
    #: carries the legacy fingerprint, OCR ``legacy_font_sample_pages`` spread
    #: pages and apply the same post-OCR refusal decision to the sample. Only a
    #: sample that still carries the fingerprint with no Devanagari parks.
    legacy_font_sample: bool
    legacy_font_sample_pages: int
    t1_table_confidence_min: float
    t2_indic_self_check_min_ratio: float
    t2_indic_self_check_min_chars: int
    t2_indic_self_check_min_line_chars: int
    #: W2-B residual: read into AcquirePolicy but no production consumer yet;
    #: removal requires editing fmd/acquire/tiers.py (outside this slice).
    adjudication_sample_rate: float


class AcquireAnomalyThresholds(ConfigModel):
    """Repetition-loop / entropy-collapse thresholds (never constants in code)."""

    block_length_multiplier: float
    entropy_ratio_floor: float
    min_block_chars: int
    min_page_chars: int
    repeated_block_min_occurrences: int
    ocr_block_chars_cap: int
    ocr_page_chars_cap: int
    ocr_repeated_substring_ratio: float
    ocr_truncated_page_min_chars: int
    ocr_truncated_page_min_pages: int
    ocr_truncated_page_min_drop_ratio: float
    ocr_truncated_tail_min_pages: int


class T2ModelsConfig(ConfigModel):
    det: str | None = None
    rec: str | None = None
    rec_keys: str | None = None
    lang_rec: str | None = None
    source: str | None = None
    sha256: dict[str, str] = Field(default_factory=dict)
    artifacts_root: str | None = None


class T2ServiceConfig(ConfigModel):
    backend: str | None = None
    hub_id: str | None = None
    served_name: str | None = None
    vllm_url: str | None = None
    json_mode: bool = False
    bbox_space: str | None = None
    dpi: int | None = None
    max_pages: int | None = None
    max_side_px: int | None = None
    timeout_s: float | None = None


class AcquireBackend(ConfigModel):
    tool: str
    model: str
    granularity: AcquireGranularity
    endpoint_env: str | None = None
    backend: str | None = None
    device: str | None = None
    min_free_vram_gib: float | None = None
    oom_split_max_splits: int | None = None
    artifacts_path: str | None = None
    max_seconds: float | None = None
    seconds_per_page: float | None = None
    dpi: int | None = None
    max_side_px: int | None = None
    min_box_confidence: float | None = None
    min_box_confidence_devanagari: float | None = None
    conjunct_risk_score_max: float | None = None
    normalise_devanagari_digits: bool = False
    models: T2ModelsConfig | None = None
    service: T2ServiceConfig | None = None


class OutlineConfig(ConfigModel):
    heading_max_chars: int
    heading_max_words: int
    all_caps_min_words: int
    numbered_max_words: int
    numbered_min_sequence: int
    devanagari_min_ratio: float
    devanagari_min_words: int
    docling_labels: list[str]
    furniture_labels: list[str]
    max_nodes: int


class AcquireBBoxPolicy(ConfigModel):
    page_epsilon: float
    gate_tiers: list[str] = Field(default_factory=list)


class AcquireBatchConfig(ConfigModel):
    """Batched acquisition (W10): one CUDA page-batch per server restart.

    Validated strictly (unknown keys rejected in the loader): a typo here must
    fail config load, not silently change how a 1,000-page backlog is cut.
    """

    model_config = ConfigDict(extra="forbid")

    #: Target converted pages per cycle. Sizing is evaluated only at document
    #: boundaries: the document that crosses the limit is always converted in
    #: full and extracted in the same cycle, and no further document starts.
    #: Default 100 — break-even measured at ~20–25 pages/cycle (CUDA
    #: 0.166–0.9 s/page vs CPU 1.0–3.8 s/page, ~20–25 s per server restart);
    #: 100 leaves margin.
    pages: int = 100
    #: Docling device for the acquisition phase. CUDA only (invariant 11):
    #: `cpu` and `auto` are refused by fmd.acquire.tiers.docling_device, so the
    #: registry pins `cuda` and rejects any other value at load time.
    device: Literal["cuda"] = "cuda"
    #: Server-control script (start|stop|status|probe contract). Unset means no
    #: controller is configured; a GPU phase then fails hard (invariant 11).
    #: A configured script that is missing on the host is also a hard error.
    server_script: str | None = None
    #: Leave the model server running after the batched run ends. Default off:
    #: every exit path stops the server (try/finally).
    keep_server: bool = False
    #: /health readiness poll ceiling for `wait_ready` after a server start.
    poll_timeout_s: int = 180
    #: Post-CUDA restart grace: free VRAM (GiB) required before re-starting the
    #: text model (26B @ 64k needs ~13 GiB). Bounded polling and retries below
    #: keep an autonomous run from dying when Docling's CUDA context releases
    #: its VRAM a few seconds late.
    server_min_free_vram_gib: float = 15.0
    #: Bounded restart attempts; the final failure is still an honest error.
    restart_attempts: int = 3
    #: Max total VRAM grace wait per attempt, and the poll spacing within it.
    restart_grace_s: float = 60.0
    restart_probe_interval_s: float = 5.0
    #: Delay after a failed attempt before the next start (seconds).
    restart_retry_delay_s: float = 5.0
    #: How far free VRAM may sit below the pre-window baseline before the
    #: window is judged to have leaked VRAM. A driver's bookkeeping moves a
    #: few MiB; a CUDA context or ONNX session is hundreds of MiB. The residual
    #: is named (holder pid/process/bytes) in the restart error, never waited
    #: out by lowering the text-model floor.
    vram_residual_tolerance_gib: float = 0.1
    #: Double buffering (wave v1-w4): while a cycle's extraction phase keeps
    #: the GPU busy, this many next-batch documents' bytes are read off-thread
    #: (object store only — never a converter or the model server). 0 disables
    #: the prefetch worker; the acquire loop then reads live as before.
    prefetch_documents: int = 4
    #: Byte ceiling for the prefetch buffer (MiB): the document count alone
    #: does not bound memory (4 large PDFs can be GiBs). A document that would
    #: cross it is not buffered (read live instead) and the drop is counted.
    prefetch_max_mib: int = 512
    #: Automatic phase control for ``fmd acquire`` (FMD-CLOUD-030): acquisition
    #: runs inside an automatic stop-convert-restart GPU window (still zero LLM
    #: calls); without a server controller it fails hard (invariant 11).
    #: Disable for a strictly no-server-touching acquire run.
    phased_acquire: bool = True
    #: Automatic phased route for the worker's extract stage: when the batch
    #: config and a server controller exist, the worker drives the batched
    #: stop→acquire→start→extract cycles instead of the fused CPU loop — no
    #: manual server stop/start. ``FMD_PHASED_EXTRACT=off`` overrides per shell.
    phased_extract: bool = True

    @field_validator("device", mode="before")
    @classmethod
    def _cuda_only(cls, value: Any) -> str:
        if value != "cuda":
            raise ValueError(
                f"batch.device {value!r} is outside the known set (cuda); "
                "cpu/auto are rejected by invariant 11"
            )
        return value


class AcquireCacheConfig(ConfigModel):
    """Parse-cache payload schema version (W10).

    Must agree with ``fmd.acquire.parse_cache.PARSE_SCHEMA_VERSION``; the
    loader cross-checks the two so the YAML and the code cannot drift apart
    silently. Bumping it invalidates every stored parse.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1


class TimeoutSpec(ConfigModel):
    connect: float | None = None
    read: float | None = None
    write: float | None = None
    pool: float | None = None


class RetrySpec(ConfigModel):
    max_attempts: int
    base_delay_s: float
    max_delay_s: float
    max_retry_after_s: float


class TransferSpec(ConfigModel):
    base_s: float
    min_bytes_per_s: float
    max_s: float
    projection_min_elapsed_s: float
    projection_min_bytes: int


class OutageSpec(ConfigModel):
    threshold: int
    min_hosts: int
    window_s: float
    budget_s: float
    probe_interval_s: float
    probe_max_interval_s: float
    probe_urls: list[str]
    probe_timeout_s: float


class WebFetchPolicyConfig(ConfigModel):
    tiers: dict[str, TimeoutSpec]
    robots: TimeoutSpec
    robots_escalate_transport: bool
    canonicalise_https: bool
    max_page_bytes: int
    frontier_lease_s: float
    blocked_recheck_s: float
    ca_bundle: str
    ca_bundles: dict[str, str]
    retry: RetrySpec
    robots_retry: RetrySpec | None = None
    transfer: TransferSpec
    timeout_requeue_s: float
    slow_transfer_domain_aborts: int
    not_found_recheck_days: float
    failed_recheck_days: float
    max_frontier_backoff_s: float
    revive_max_per_run: int | None = None
    saturation_threshold: float
    outage: OutageSpec
    hosts: dict[str, TimeoutSpec] = Field(default_factory=dict)


class WebCrawlPolicyConfig(ConfigModel):
    max_in_flight: int
    submit_window_multiple: int
    admission_max_queued: int
    admission_per_domain_cap: int
    domain_exhaustion: bool
    max_domains_per_run: int


class WebPolitenessConfig(ConfigModel):
    browser_tier: str
    robots_enforced_before_tiers: bool
    block_evasion: bool
    note: str | None = None
    default_rps: float
    crawl: WebCrawlPolicyConfig
    fetch: WebFetchPolicyConfig


class AcquireConfig(ConfigModel):
    """Typed view of ``config/acquire.yaml`` (brief §9 text layer)."""

    version: str
    tiers: AcquireTierThresholds
    outline: OutlineConfig
    anomaly: AcquireAnomalyThresholds
    backends: dict[str, AcquireBackend]
    bbox: AcquireBBoxPolicy
    batch: AcquireBatchConfig | None = None
    cache: AcquireCacheConfig | None = None
    web_politeness: WebPolitenessConfig


# --------------------------------------------------------------------------- planning


class PlanPhaseAConfig(ConfigModel):
    """Pre-fetch acceptance/abstention thresholds (URL/anchor/extension only)."""

    min_score: float
    margin: float
    acquire_floor: float


class NavigationPolicyConfig(ConfigModel):
    min_lines: int
    max_label_words: int
    max_label_chars: int
    min_label_ratio: float
    max_prose_ratio: float
    max_data_ratio: float


class RelevancePolicyConfig(ConfigModel):
    enabled: bool
    min_hits: int
    programme_tokens: list[str]
    subject_tokens: list[str]
    institution_families: list[str]
    institution_tokens: list[str]


class ProgrammeEvidencePolicyConfig(ConfigModel):
    enabled: bool


class PlanPhaseBConfig(ConfigModel):
    """Post-acquisition text sampling and acceptance thresholds."""

    text_sample_chars: int
    max_headings: int
    min_score: float
    margin: float
    min_independent_signals: int | None = None
    recurring_min: int | None = None
    table_min_rows: int | None = None
    navigation: NavigationPolicyConfig | None = None
    relevance: RelevancePolicyConfig | None = None
    programme_evidence: ProgrammeEvidencePolicyConfig | None = None


_FAMILY_NAME = re.compile(r"^[a-z][a-z0-9_]*$")


class PlanConfig(ConfigModel):
    """Typed view of ``config/plan.yaml`` (two-phase planning)."""

    version: str
    phase_a: PlanPhaseAConfig
    phase_b: PlanPhaseBConfig
    # Ordered acquire/extract queue priority by documents.extraction_family.
    # Required (no hidden code default, invariant 11); validated family
    # identifiers are bound as SQL parameters by _queue_order.
    extraction_queue_family_priority: list[str]

    @field_validator("extraction_queue_family_priority")
    @classmethod
    def _validate_family_priority(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("extraction_queue_family_priority must not be empty")
        seen: set[str] = set()
        for family in value:
            if not _FAMILY_NAME.fullmatch(family):
                raise ValueError(f"invalid extraction family {family!r}")
            if family in seen:
                raise ValueError(f"duplicate extraction family {family!r}")
            seen.add(family)
        return value


# --------------------------------------------------------------------------- exams


class Registration(ConfigModel):
    opens: str | None = None
    closes: str | None = None
    sitting_dates: Any | None = None


class Exam(ConfigModel):
    id: str
    name: str
    #: Other printed forms of the same exam (an older acronym, the expanded
    #: name). Identity only: the catalogue still has one entry per exam.
    aliases: list[str] = Field(default_factory=list)
    scope: str
    country: str
    provider: str
    #: The provider's official page, when the printed evidence names it.
    official_url: str | None = None
    state: str | list[str] | None = None
    used_for_mlt: bool | str = False
    requires_exam: bool = True
    requires_travel: bool = True
    remote_options: bool = False
    fee_amount: float | None = None
    currency: str | None = None
    notes: str | None = None
    registration: Registration | None = None


class LanguageTest(ConfigModel):
    id: str
    name: str
    requires_travel: bool = True
    remote_options: bool = False


class ExamsConfig(ConfigModel):
    exams: list[Exam]
    language_tests: list[LanguageTest] = Field(default_factory=list)
    past_papers_policy: dict[str, Any] = Field(default_factory=dict)


# --------------------------------------------------------------------------- cost rules


class CurrencyRules(ConfigModel):
    base: str = "INR"
    fx_sensitivity_pct: float = 10.0
    as_of_required: bool = True


class LivingScenario(ConfigModel):
    components: list[str] = Field(default_factory=list)
    notes: str | None = None


class StudentWorkRule(ConfigModel):
    legal_hours_per_week: float = 0.0
    cap_pct_of_tcoa: float = 0.0
    label: str = "informal_earnings"


class DSR25Rules(ConfigModel):
    formula: str
    horizon_years: int = 1
    bands: dict[str, dict[str, float]] = Field(default_factory=dict)
    always_publish_inputs: bool = True


class AffordabilityGap(ConfigModel):
    formula: str
    flag_above: float = 1.0


class FinancingScope(ConfigModel):
    schemes: list[str] = Field(default_factory=list)
    notes: str | None = None
    fx_band_required: bool = False


class CostRulesConfig(ConfigModel):
    currency: CurrencyRules
    cost_categories: list[str]
    living_scenarios: dict[str, LivingScenario]
    modelled_defaults: dict[str, Any] = Field(default_factory=dict)
    student_work: dict[str, Any] = Field(default_factory=dict)
    dsr25: DSR25Rules
    affordability_gap: AffordabilityGap
    financing_scopes: dict[str, FinancingScope] = Field(default_factory=dict)
    loan_defaults: dict[str, Any] = Field(default_factory=dict)
    financing_labeling: dict[str, Any] = Field(default_factory=dict)
