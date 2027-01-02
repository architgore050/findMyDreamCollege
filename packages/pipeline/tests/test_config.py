from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from fmd.config import ConfigError, load_registry
from fmd.config.loader import interpolate_env


def _read(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _write(path: Path, payload: dict) -> None:
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def test_valid_registry_loads(registry) -> None:
    assert "IN" in registry.countries.enabled
    assert registry.countries.enabled["IN"].capabilities is not None
    assert len(registry.sources.sources) >= 20
    assert all(source.adapter for source in registry.sources.sources)
    assert all(source.adapter for source in registry.sources.enabled)
    assert abs(sum(registry.weights.weights.values()) - 100.0) < 1e-9
    assert registry.weights.filters
    assert registry.models.profiles["bulk_extract"].provider == "local"
    # The live profile set. OCR is an acquisition stage, never a router profile;
    # `hard_pdf` is the hosted fallback and reads the shared FMD_API_MODEL;
    # `programme_equivalence` is the W9 Tier-2 classifier (config/programmes.yaml);
    # `verdict_live` is the w13 live-verdict research profile (docs/v1/eval/07).
    assert set(registry.models.profiles) == {
        "bulk_extract",
        "hard_pdf",
        "entity_adjudication",
        "nlp_rubric",
        "verify",
        "programme_equivalence",
        "verdict_live",
        "gapfill",
        "embed",
    }
    assert registry.models.profiles["hard_pdf"].provider == "api"
    assert registry.models.profiles["hard_pdf"].model is None
    assert registry.models.profiles["hard_pdf"].model_env == "FMD_API_MODEL"
    assert registry.exams.exams
    assert registry.cost_rules.cost_categories
    assert registry.scorer_version and registry.weights_version


def test_no_dead_profile_fallback_field(registry) -> None:
    # Invariant 11: there is no per-profile fallback switch. A profile that
    # declares one is a strict-config error, not an ignored extra.
    from fmd.config.models import ProfileConfig

    assert "allow_fallback" not in ProfileConfig.model_fields
    assert not hasattr(registry.models.profiles["bulk_extract"], "allow_fallback")


@pytest.mark.parametrize(
    ("filename", "mutate"),
    [
        ("weights.yaml", lambda d: d.__setitem__("typo_top", 1)),
        ("weights.yaml", lambda d: d["salary"].__setitem__("typo_salary", 1)),
        ("models.yaml", lambda d: d["profiles"]["bulk_extract"].__setitem__("typo_profile", 1)),
        ("models.yaml", lambda d: d["providers"]["local"].__setitem__("typo_provider", 1)),
        ("sources.yaml", lambda d: d["sources"][0]["params"].__setitem__("typo_param", 1)),
        ("exams.yaml", lambda d: d.__setitem__("typo_exams", 1)),
        ("acquire.yaml", lambda d: d["tiers"].__setitem__("typo_tiers", 1)),
        ("acquire.yaml", lambda d: d["web_politeness"]["fetch"].__setitem__("typo_fetch", 1)),
        ("acquire.yaml", lambda d: d["web_politeness"]["crawl"].__setitem__("typo_crawl", 1)),
        ("plan.yaml", lambda d: d["phase_b"].__setitem__("typo_phase_b", 1)),
    ],
)
def test_unknown_config_key_fails_startup(config_dir: Path, filename: str, mutate) -> None:
    path = config_dir / filename
    payload = _read(path)
    mutate(payload)
    _write(path, payload)
    with pytest.raises(ConfigError) as excinfo:
        load_registry(config_dir, env={})
    assert "Extra inputs are not permitted" in str(excinfo.value)
    assert "typo_" in str(excinfo.value)


def test_domain_exhaustion_registry_env_overrides(config_dir: Path, monkeypatch) -> None:
    """The two exhaustion keys are typed strict registry data, env-overridable."""
    monkeypatch.setenv("FMD_CRAWL_DOMAIN_EXHAUSTION", "false")
    monkeypatch.setenv("FMD_CRAWL_MAX_DOMAINS", "3")
    import os

    registry = load_registry(config_dir, env=os.environ)
    crawl = registry.acquire.web_politeness.crawl
    assert crawl.domain_exhaustion is False
    assert crawl.max_domains_per_run == 3

    monkeypatch.setenv("FMD_CRAWL_DOMAIN_EXHAUSTION", "true")
    monkeypatch.setenv("FMD_CRAWL_MAX_DOMAINS", "30")
    registry = load_registry(config_dir, env=os.environ)
    assert registry.acquire.web_politeness.crawl.domain_exhaustion is True
    assert registry.acquire.web_politeness.crawl.max_domains_per_run == 30


def test_weights_must_sum_to_100(config_dir: Path) -> None:
    path = config_dir / "weights.yaml"
    payload = _read(path)
    payload["weights"]["outcomes"] = 31
    _write(path, payload)
    with pytest.raises(ConfigError) as excinfo:
        load_registry(config_dir, env={})
    message = str(excinfo.value)
    assert "must sum to 100" in message
    assert "weights.yaml" in message


def test_legacy_font_probe_must_not_park_on_weaker_evidence_than_routing(
    config_dir: Path,
) -> None:
    path = config_dir / "acquire.yaml"
    payload = _read(path)
    payload["tiers"]["legacy_font_probe_min_score"] = 1
    _write(path, payload)

    with pytest.raises(ConfigError) as excinfo:
        load_registry(config_dir, env={})

    assert "legacy_font_probe_min_score" in str(excinfo.value)


def test_legacy_font_sample_needs_at_least_one_page(config_dir: Path) -> None:
    path = config_dir / "acquire.yaml"
    payload = _read(path)
    payload["tiers"]["legacy_font_sample_pages"] = 0
    _write(path, payload)

    with pytest.raises(ConfigError) as excinfo:
        load_registry(config_dir, env={})

    assert "legacy_font_sample_pages" in str(excinfo.value)


def test_unknown_adapter_is_rejected(config_dir: Path) -> None:
    path = config_dir / "sources.yaml"
    payload = _read(path)
    payload["sources"][0]["adapter"] = "does_not_exist"
    _write(path, payload)
    with pytest.raises(ConfigError) as excinfo:
        load_registry(config_dir, env={})
    message = str(excinfo.value)
    assert "unknown adapter 'does_not_exist'" in message
    assert "Known adapters" in message


def test_null_adapter_is_rejected(config_dir: Path) -> None:
    path = config_dir / "sources.yaml"
    payload = _read(path)
    payload["sources"][0]["adapter"] = None
    _write(path, payload)
    with pytest.raises(ConfigError) as excinfo:
        load_registry(config_dir, env={})
    assert "`adapter` is null" in str(excinfo.value)


def _discovery_source(payload: dict, source_id: str) -> dict:
    return next(source for source in payload["sources"] if source["id"] == source_id)


def test_discovery_source_without_params_is_rejected(config_dir: Path) -> None:
    path = config_dir / "sources.yaml"
    payload = _read(path)
    _discovery_source(payload, "searxng").pop("params", None)
    _write(path, payload)
    with pytest.raises(ConfigError) as excinfo:
        load_registry(config_dir, env={})
    message = str(excinfo.value)
    assert "discovery sources need a `params` block" in message
    assert "searxng" in message


def test_discovery_source_missing_required_param_is_rejected(config_dir: Path) -> None:
    path = config_dir / "sources.yaml"
    payload = _read(path)
    _discovery_source(payload, "common_crawl_index")["params"]["pdf_url_patterns"] = []
    _write(path, payload)
    with pytest.raises(ConfigError) as excinfo:
        load_registry(config_dir, env={})
    message = str(excinfo.value)
    assert "params.pdf_url_patterns" in message
    assert "common_crawl" in message


def test_invalid_family_url_scope_pattern_is_rejected(config_dir: Path) -> None:
    path = config_dir / "sources.yaml"
    payload = _read(path)
    _discovery_source(payload, "counselling_rajasthan")["params"][
        "extraction_family_url_patterns"
    ] = ["(unclosed"]
    _write(path, payload)
    with pytest.raises(ConfigError) as excinfo:
        load_registry(config_dir, env={})
    message = str(excinfo.value)
    assert "extraction_family_url_patterns" in message
    assert "sources.yaml" in message


def test_discovery_params_are_registry_data(registry) -> None:
    searxng = registry.sources.by_id("searxng")
    crawl = registry.sources.by_id("common_crawl_index")
    assert searxng is not None and searxng.params is not None
    assert crawl is not None and crawl.params is not None
    assert searxng.params.query_templates
    rendered = " ".join(searxng.params.query_templates)
    # Placement and curriculum are evidence families with their own schema:
    # discovery must ask for them, not only for the generic programme name.
    assert "placement report" in rendered
    assert "syllabus" in rendered
    assert "internship regulation" in rendered
    assert crawl.params.domain_suffixes
    assert crawl.params.pdf_url_patterns
    assert crawl.params.index_glob


def test_enabled_country_requires_capabilities(config_dir: Path) -> None:
    path = config_dir / "countries.yaml"
    payload = _read(path)
    payload["countries"]["PH"]["enabled"] = True
    payload["countries"]["PH"].pop("capabilities", None)
    _write(path, payload)
    with pytest.raises(ConfigError) as excinfo:
        load_registry(config_dir, env={})
    message = str(excinfo.value)
    assert "enabled country 'PH' has no `capabilities` block" in message


def test_unknown_filter_implementation_is_rejected(config_dir: Path) -> None:
    path = config_dir / "weights.yaml"
    payload = _read(path)
    payload["filters"].append("no_such_filter")
    _write(path, payload)
    with pytest.raises(ConfigError) as excinfo:
        load_registry(config_dir, env={})
    assert "has no implementation name" in str(excinfo.value)


def test_missing_config_file_is_actionable(config_dir: Path) -> None:
    (config_dir / "models.yaml").unlink()
    with pytest.raises(ConfigError) as excinfo:
        load_registry(config_dir, env={})
    assert "models.yaml: file not found" in str(excinfo.value)


# ------------------------------------------------- programmes.yaml strictness
#
# The tenth registry file decides whether a programme is admitted to the pool.
# A typo here must fail the load rather than silently admit everything.


def _programmes_payload(config_dir: Path) -> dict:
    return _read(config_dir / "programmes.yaml")


def test_programmes_empty_include_patterns_is_rejected(config_dir: Path) -> None:
    path = config_dir / "programmes.yaml"
    payload = _programmes_payload(config_dir)
    payload["countries"]["IN"]["include_patterns"] = []
    _write(path, payload)
    with pytest.raises(ConfigError) as excinfo:
        load_registry(config_dir, env={})
    message = str(excinfo.value)
    assert "programmes.yaml" in message
    assert "countries.IN.include_patterns" in message
    assert "must not be empty when declared" in message


def test_programmes_empty_exclude_patterns_is_rejected(config_dir: Path) -> None:
    path = config_dir / "programmes.yaml"
    payload = _programmes_payload(config_dir)
    payload["countries"]["IN"]["exclude_patterns"] = []
    _write(path, payload)
    with pytest.raises(ConfigError) as excinfo:
        load_registry(config_dir, env={})
    message = str(excinfo.value)
    assert "programmes.yaml" in message
    assert "countries.IN.exclude_patterns" in message
    assert "must not be empty when declared" in message


@pytest.mark.parametrize("pattern", [".*", "^.*$", "(?s).*"])
def test_programmes_catch_all_pattern_is_rejected(config_dir: Path, pattern: str) -> None:
    path = config_dir / "programmes.yaml"
    payload = _programmes_payload(config_dir)
    payload["countries"]["IN"]["include_patterns"].append(pattern)
    _write(path, payload)
    with pytest.raises(ConfigError) as excinfo:
        load_registry(config_dir, env={})
    message = str(excinfo.value)
    assert "programmes.yaml" in message
    assert "countries.IN.include_patterns" in message
    assert "catch-all pattern" in message
    assert "MBBS" in message


def test_programmes_unknown_top_level_key_is_rejected(config_dir: Path) -> None:
    path = config_dir / "programmes.yaml"
    payload = _programmes_payload(config_dir)
    payload["countriez"] = {}
    _write(path, payload)
    with pytest.raises(ConfigError) as excinfo:
        load_registry(config_dir, env={})
    message = str(excinfo.value)
    assert "programmes.yaml" in message
    assert "countriez" in message


def test_programmes_unknown_taxonomy_key_is_rejected(config_dir: Path) -> None:
    path = config_dir / "programmes.yaml"
    payload = _programmes_payload(config_dir)
    payload["countries"]["IN"]["include_patternz"] = [r"\bmlt\b"]
    _write(path, payload)
    with pytest.raises(ConfigError) as excinfo:
        load_registry(config_dir, env={})
    message = str(excinfo.value)
    assert "programmes.yaml" in message
    assert "include_patternz" in message


def test_programmes_missing_definition_is_rejected(config_dir: Path) -> None:
    path = config_dir / "programmes.yaml"
    payload = _programmes_payload(config_dir)
    payload.pop("definition")
    _write(path, payload)
    with pytest.raises(ConfigError) as excinfo:
        load_registry(config_dir, env={})
    message = str(excinfo.value)
    assert "programmes.yaml" in message
    assert "definition" in message


def test_env_interpolation_defaults_and_unresolved(monkeypatch) -> None:
    env = {"SET_VAR": "value"}
    assert interpolate_env("${SET_VAR}", env) == "value"
    assert interpolate_env("${MISSING:-fallback}", env) == "fallback"
    assert interpolate_env("prefix-${SET_VAR}", env) == "prefix-value"
    assert interpolate_env("${MISSING}", env) is None
    with pytest.raises(ConfigError):
        interpolate_env("prefix-${MISSING}", env)


def test_unresolved_api_profile_is_reported_not_crashing(registry) -> None:
    # config/models.yaml deliberately has empty API env vars in tests.
    profile = registry.models.profiles["hard_pdf"]
    assert profile.model is None
    assert registry.models.providers["api"].base_url is None


def test_honoured_registry_keys_change_behaviour(config_dir: Path) -> None:
    """Every newly typed key has a real consumer: changing it changes output."""

    from datetime import UTC, datetime, timedelta

    from fmd.filters import evaluate
    from fmd.filters.impl import FilterContext
    from fmd.score.config import ScoringConfig
    from fmd.score.quantiles import QuantileRules
    from fmd.verify.policy import VerifyPolicy

    base = load_registry(config_dir, env={})
    assert VerifyPolicy.load(base.models).repair_attempts_per_claim == 1

    weights_path = config_dir / "weights.yaml"
    payload = _read(weights_path)
    payload["filter_policy"]["stale_exam_window_ttl_days"] = 10
    payload["confidence_penalties"]["round_numbers"] = 0.33
    payload["salary"]["widen_interval_when_n_lt"] = 12
    _write(weights_path, payload)

    models_path = config_dir / "models.yaml"
    models = _read(models_path)
    models["profiles"]["verify"]["repair_attempts_per_claim"] = 2
    _write(models_path, models)

    changed = load_registry(config_dir, env={})
    scoring = ScoringConfig.from_config(changed.weights, changed.predicates)
    assert scoring.confidence_penalty_weights["round_numbers"] == 0.33
    assert QuantileRules.from_config(base.weights.salary).widen_factor(6) == pytest.approx(5.0**0.5)
    assert QuantileRules.from_config(changed.weights.salary).widen_factor(6) == pytest.approx(
        2.0**0.5
    )
    assert VerifyPolicy.load(changed.models).repair_attempts_per_claim == 2

    # TTL change flips a 5-day-old registration window from stale/unknown to pass.
    now = datetime(2026, 12, 5, 12, 0, tzinfo=UTC)
    claims = [
        {
            "predicate": "exam.name",
            "value": "MHT CET (PCB)",
            "qualifier": {"exam_id": "mht_cet_pcb"},
            "method": "extracted",
            "confidence": 1.0,
            "verification_status": "supported",
        },
        {
            "predicate": "exam.registration_closes",
            "value": "2026-12-15T23:59:00",
            "qualifier": {"exam_id": "mht_cet_pcb"},
            "observed_at": now - timedelta(days=5),
            "method": "extracted",
            "confidence": 1.0,
            "verification_status": "supported",
        },
    ]
    program = {"institution_country": "IN", "claims": claims}
    profile = {"target_intake_year": 2027}
    fresh_ctx = FilterContext.from_registry(base, now=now)
    relaxed_ctx = FilterContext.from_registry(changed, now=now)
    assert (
        evaluate("exam_registration_open", program, profile, context=fresh_ctx).result == "unknown"
    )
    assert (
        evaluate("exam_registration_open", program, profile, context=relaxed_ctx).result == "pass"
    )
