"""Per-host CA bundles: trust the missing intermediate, never disable TLS."""

from __future__ import annotations

import ssl

import pytest

from fmd.net.policy import (
    FetchPolicy,
    ca_context,
    fetch_policy_from_mapping,
    get_fetch_policy,
    host_bundle,
    resolve_bundle_path,
)

BUNDLE = "certs/sectigo_public_server_authentication_ca_dv_r36.pem"


def test_host_bundle_chooses_the_longest_suffix() -> None:
    bundles = {"gov.in": "broad.pem", "naac.gov.in": BUNDLE}
    assert host_bundle(bundles, "https://naac.gov.in/index.php") == BUNDLE
    assert host_bundle(bundles, "https://www.naac.gov.in/x") == BUNDLE
    assert host_bundle(bundles, "https://ugc.gov.in/") == "broad.pem"
    assert host_bundle(bundles, "https://example.ac.in/") is None
    assert host_bundle(bundles, "not a url") is None


def test_fetch_policy_parses_host_bundles_and_keeps_verification_on() -> None:
    policy = fetch_policy_from_mapping({"ca_bundles": {"naac.gov.in": BUNDLE}, "ca_bundle": ""})
    assert policy.ca_bundles == {"naac.gov.in": BUNDLE}
    assert policy.bundle_for("https://naac.gov.in/a.pdf").endswith(BUNDLE)
    assert policy.bundle_for("https://example.ac.in/a.pdf") is None
    verify = policy.verify_for("https://naac.gov.in/a.pdf")
    assert isinstance(verify, ssl.SSLContext)
    # An unknown host keeps system roots: verification is never switched off.
    assert policy.verify_for("https://example.ac.in/a.pdf") is True


def test_relative_bundle_paths_resolve_under_the_config_directory() -> None:
    resolved = resolve_bundle_path(BUNDLE)
    assert resolved.endswith(BUNDLE)
    assert "config" in resolved.split("/")


def test_an_unresolvable_config_dir_is_an_error_not_a_raw_path(monkeypatch) -> None:
    import fmd.paths

    def missing():
        raise fmd.paths.PathResolutionError("no config registry on disk")

    monkeypatch.setattr(fmd.paths, "resolve_config_dir", missing)
    with pytest.raises(fmd.paths.PathResolutionError):
        resolve_bundle_path(BUNDLE)


def test_a_broken_registry_is_an_error_not_documented_defaults(monkeypatch) -> None:
    from fmd.config import ConfigError

    get_fetch_policy.cache_clear()
    try:
        monkeypatch.setattr(
            "fmd.config.get_registry",
            lambda: (_ for _ in ()).throw(ConfigError("bad registry")),
        )
        with pytest.raises(ConfigError):
            get_fetch_policy()
    finally:
        get_fetch_policy.cache_clear()


def test_an_unreadable_bundle_degrades_to_system_roots_not_to_verify_off(tmp_path, caplog) -> None:
    missing = tmp_path / "nope.pem"
    assert ca_context(str(missing)) is True
    assert "could not be loaded" in caplog.text


def test_empty_policy_is_the_system_roots():
    assert FetchPolicy().ca_bundles == {}
    assert FetchPolicy().verify_for("https://naac.gov.in/") is True


def test_httpx_fetcher_pools_one_client_per_trust_setting(monkeypatch) -> None:
    from fmd.fetch.ladder import HttpxFetcher

    policy = fetch_policy_from_mapping({"ca_bundles": {"naac.gov.in": BUNDLE}})
    monkeypatch.setattr("fmd.fetch.ladder.get_fetch_policy", lambda: policy)
    fetcher = HttpxFetcher()
    try:
        first = fetcher._get_client("https://naac.gov.in/a.pdf")
        same = fetcher._get_client("https://naac.gov.in/b.pdf")
        other = fetcher._get_client("https://example.ac.in/c.pdf")
        assert first is same  # one pooled client per trust setting
        assert first is not other
    finally:
        fetcher.close()
