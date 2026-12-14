"""Host matching: one rule for the institution graph, the crawler and the planner.

Pure and offline. The cases are the real mismatches: the inventory stores the
seed host it printed (``www.ruhsraj.org``) while the crawl stores the
registrable domain it visited (``ruhsraj.org``), and a suffix that is not a
whole label sequence must never match.
"""

from __future__ import annotations

from fmd.domains import (
    best_entity_match,
    host_matches,
    label_suffixes,
    normalise_host,
    seed_variants,
)


def test_normalise_host_strips_case_trailing_dot_and_seed_prefix() -> None:
    assert normalise_host("WWW.Ruhsraj.ORG.") == "ruhsraj.org"
    assert normalise_host("ruhsraj.org") == "ruhsraj.org"
    assert normalise_host("  www.files.ruhsraj.org  ") == "files.ruhsraj.org"
    assert normalise_host(None) == ""
    assert normalise_host(".") == ""


def test_www_host_and_bare_host_are_the_same_site() -> None:
    assert host_matches("www.ruhsraj.org", "ruhsraj.org")
    assert host_matches("ruhsraj.org", "www.ruhsraj.org")


def test_subdomain_belongs_to_its_domain() -> None:
    assert host_matches("files.ruhsraj.org", "ruhsraj.org")
    assert host_matches("a.b.ruhsraj.org", "ruhsraj.org")
    # ...but never upward: a document on the parent is not the subdomain's.
    assert not host_matches("ruhsraj.org", "files.ruhsraj.org")


def test_suffix_matches_only_on_whole_labels() -> None:
    assert not host_matches("evilsite-ruhsraj.org", "ruhsraj.org")
    assert not host_matches("ruhsraj.org.evil.com", "ruhsraj.org")
    assert not host_matches("notruhsraj.org", "ruhsraj.org")
    assert host_matches("ruhsraj.org.evil.com", "evil.com")
    assert not host_matches("", "ruhsraj.org")
    assert not host_matches("ruhsraj.org", "")


def test_label_suffixes_are_whole_labels_longest_first() -> None:
    assert label_suffixes("files.ruhsraj.org") == ["files.ruhsraj.org", "ruhsraj.org", "org"]
    assert label_suffixes("www.RUHSRAJ.org.") == ["ruhsraj.org", "org"]
    assert label_suffixes("") == []


def test_seed_variants_include_the_stored_seed_prefix() -> None:
    assert seed_variants("ruhsraj.org") == [
        "ruhsraj.org",
        "org",
        "www.ruhsraj.org",
        "www.org",
    ]


def test_best_entity_match_prefers_the_longest_domain() -> None:
    by_host = {"ruhsraj.org": 1, "medical.ruhsraj.org": 2}
    assert best_entity_match("medical.ruhsraj.org", by_host) == 2
    assert best_entity_match("files.medical.ruhsraj.org", by_host) == 2
    assert best_entity_match("nursing.ruhsraj.org", by_host) == 1
    assert best_entity_match("unknown.example.org", by_host) is None


def test_best_entity_match_accepts_two_spellings_of_one_entity() -> None:
    assert best_entity_match("ruhsraj.org", {"www.ruhsraj.org": 7, "ruhsraj.org": 7}) == 7


def test_best_entity_match_never_guesses_between_entities() -> None:
    # Two spellings of the same host linked to different institutions: the
    # longest match is a tie, and a tie is not an answer.
    assert best_entity_match("ruhsraj.org", {"www.ruhsraj.org": 7, "ruhsraj.org": 8}) is None
    # A specific domain still outranks the ambiguous parent.
    assert (
        best_entity_match(
            "files.ruhsraj.org", {"www.ruhsraj.org": 7, "ruhsraj.org": 8, "files.ruhsraj.org": 9}
        )
        == 9
    )
