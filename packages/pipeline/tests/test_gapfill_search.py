"""SearXNG endpoint resolution: env -> registry -> compose localhost."""

from __future__ import annotations

from fmd.gapfill.search import SearchEndpoint, resolve_searxng_base_url


def test_operator_export_wins() -> None:
    endpoint = resolve_searxng_base_url(
        "http://searxng:8080",
        environ={"SEARXNG_URL": "http://127.0.0.1:9999"},
        resolves=lambda host: False,
    )

    assert endpoint == SearchEndpoint("http://127.0.0.1:9999", "environment")


def test_registry_url_is_used_when_its_host_resolves() -> None:
    endpoint = resolve_searxng_base_url(
        "http://searxng:8080", environ={}, resolves=lambda host: host == "searxng"
    )

    assert endpoint == SearchEndpoint("http://searxng:8080", "registry")


def test_compose_localhost_port_when_the_docker_hostname_does_not_resolve() -> None:
    endpoint = resolve_searxng_base_url(
        "http://searxng:8080",
        environ={"SEARXNG_PORT": "8899"},
        resolves=lambda host: host == "127.0.0.1",
    )

    assert endpoint == SearchEndpoint("http://127.0.0.1:8899", "compose")


def test_compose_default_port() -> None:
    endpoint = resolve_searxng_base_url(
        "http://searxng:8080", environ={}, resolves=lambda host: host == "127.0.0.1"
    )

    assert endpoint == SearchEndpoint("http://127.0.0.1:8888", "compose")


def test_no_resolvable_endpoint_returns_none() -> None:
    endpoint = resolve_searxng_base_url(
        "http://searxng:8080", environ={}, resolves=lambda host: False
    )

    assert endpoint is None
