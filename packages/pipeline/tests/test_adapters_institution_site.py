from __future__ import annotations

import json
import logging

import pytest
from test_adapters_support import (
    FakeLadder,
    failed_result,
    fixture_text,
    ok_result,
    with_params,
)

from fmd.adapters.base import SourceUnavailable
from fmd.adapters.institution_site import InstitutionSiteAdapter
from fmd.discover.base import DocumentRef

NIRF_LISTING = "institution_site_nirf_listing_snippet.html"
EVIDENCE_LISTING = "institution_site_evidence_listing_snippet.html"
SEED = "https://mtct.ac.in/nirf/"
DEMO_SEED = "https://demoihs.ac.in/downloads"
#: The real observed negative case (RUHS, 2026-11-17): an administrative order
#: whose URL contains "Fee" in an unrelated sense.
ADMIN_FEE_URL = (
    "https://demoihs.ac.in/files/admin/Guidelines-Fee-for-recognition-of-"
    "Institution-as-Research-Centre-for-Ph.D-Course.pdf"
)


@pytest.fixture
def adapter(registry):
    return InstitutionSiteAdapter(registry.sources.by_id("institution_sites"))


def test_document_refs_are_scored_and_pdf_only(adapter) -> None:
    refs = adapter.parse_listing(fixture_text(NIRF_LISTING), base_url=SEED)
    urls = [ref.url for ref in refs]
    assert urls
    assert all(url.lower().endswith(".pdf") for url in urls)
    assert not any(url.endswith((".docx", ".xlsx")) for url in urls)
    assert not any("wp-login" in url for url in urls)
    assert any("NIRF-2026-College-Category-Data.pdf" in url for url in urls)
    # Highest-scoring link first, deterministically.
    scores = [ref.metadata["link_score"] for ref in refs]
    assert scores == sorted(scores, reverse=True)
    assert all(isinstance(ref, DocumentRef) for ref in refs)
    assert all(ref.source_id == "institution_sites" for ref in refs)


def test_login_javascript_and_mailto_are_hard_skips(adapter) -> None:
    html = (
        '<a href="javascript:void(0)">Placement report</a>'
        '<a href="mailto:principal@example.ac.in">Placement</a>'
        '<a href="#placement">Placement</a>'
        '<a href="/wp-login.php?redirect=placement.pdf">Login</a>'
        '<a href="/files/placement-2025.pdf">Placement report</a>'
    )
    refs = adapter.parse_listing(html, base_url="https://example.ac.in/")
    assert [ref.url for ref in refs] == ["https://example.ac.in/files/placement-2025.pdf"]


def test_navigation_stays_on_the_registrable_domain(adapter) -> None:
    nav = adapter.parse_navigation(fixture_text(NIRF_LISTING), base_url=SEED)
    assert nav
    assert all(url.startswith("https://") for url in nav)
    assert not any("wp-login" in url for url in nav)
    assert not any(url.startswith("javascript:") for url in nav)
    # The fixture links an off-site social profile in spirit only; nothing here
    # may leave mtct.ac.in.
    assert all("mtct.ac.in" in url for url in nav)


@pytest.mark.parametrize(
    "malformed_href",
    [
        "http://[::1/files/malformed-placement.pdf",
        "https://example.ac.in:invalid/files/malformed-placement.pdf",
        "https:///files/malformed-placement.pdf",
    ],
    ids=["invalid-ipv6", "invalid-port", "missing-host"],
)
def test_malformed_urls_do_not_abort_listing(
    adapter, malformed_href: str, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG, logger="fmd.adapters.institution_site")
    base_url = "https://example.ac.in/downloads"
    html = (
        '<a href="/files/placement-report-2025.pdf">Placement Report</a>'
        f'<a href="{malformed_href}">Malformed placement report</a>'
        '<a href="/naac/ssr">NAAC SSR</a>'
    )

    refs = adapter.parse_listing(html, base_url=base_url)
    nav = adapter.parse_navigation(html, base_url=base_url)

    assert [ref.url for ref in refs] == ["https://example.ac.in/files/placement-report-2025.pdf"]
    assert nav == ["https://example.ac.in/naac/ssr"]
    assert malformed_href in caplog.text


def test_bounded_crawl_yields_documents_and_survives_404_pages(registry) -> None:
    source = registry.sources.by_id("institution_sites")
    ladder = FakeLadder({SEED: ok_result(SEED, fixture_text(NIRF_LISTING))})
    refs = list(InstitutionSiteAdapter(source, ladder=ladder).fetch(domains=[SEED]))
    assert refs
    assert all(ref.metadata["found_on"] == SEED for ref in refs)
    # Depth is bounded: navigation links are attempted but never unbounded.
    assert len(ladder.calls) <= 1 + int(source.params.max_pages_per_domain)


def test_robots_disallow_abstains(registry) -> None:
    source = registry.sources.by_id("institution_sites")
    ladder = FakeLadder(ok_result(SEED, fixture_text(NIRF_LISTING)), allowed=False)
    with pytest.raises(SourceUnavailable) as excinfo:
        list(InstitutionSiteAdapter(source, ladder=ladder).fetch(domains=[SEED]))
    assert excinfo.value.reason == "robots_disallow"


def test_empty_but_valid_page_is_not_a_failure(registry) -> None:
    source = registry.sources.by_id("institution_sites")
    ladder = FakeLadder(ok_result(SEED, "<html><body><p>Nothing published yet</p></body></html>"))
    assert list(InstitutionSiteAdapter(source, ladder=ladder).fetch(domains=[SEED])) == []


def test_unreachable_domain_abstains(registry) -> None:
    source = registry.sources.by_id("institution_sites")
    ladder = FakeLadder(failed_result(SEED, status=0, error="timeout"))
    with pytest.raises(SourceUnavailable) as excinfo:
        list(InstitutionSiteAdapter(source, ladder=ladder).fetch(domains=[SEED]))
    assert excinfo.value.reason == "unreachable"
    assert "no institution page could be read" in str(excinfo.value)


def test_mixed_readable_and_unreadable_seeds_report_pages_were_read(registry) -> None:
    """One readable seed + one dead seed is not 'no page could be read'."""
    source = registry.sources.by_id("institution_sites")
    ladder = FakeLadder(
        {
            SEED: ok_result(SEED, "<html><body>Nothing published yet</body></html>"),
            DEMO_SEED: failed_result(DEMO_SEED, status=0, error="timeout"),
        }
    )
    with pytest.raises(SourceUnavailable) as excinfo:
        list(InstitutionSiteAdapter(source, ladder=ladder).fetch(domains=[SEED, DEMO_SEED]))

    assert excinfo.value.reason == "unreachable"
    detail = str(excinfo.value)
    assert "institution page(s) were read" in detail
    assert "no matching documents" in detail
    assert "no institution page could be read" not in detail


def test_no_domain_abstains_without_fetching(registry) -> None:
    source = registry.sources.by_id("institution_sites")
    ladder = FakeLadder(ok_result(SEED, fixture_text(NIRF_LISTING)))
    with pytest.raises(SourceUnavailable) as excinfo:
        list(InstitutionSiteAdapter(source, ladder=ladder).fetch())
    assert excinfo.value.reason == "no_domain"
    assert ladder.calls == []


def test_yield_stop_rule_bounds_a_dry_crawl(registry) -> None:
    source = registry.sources.by_id("institution_sites")
    page = ok_result(SEED, fixture_text(NIRF_LISTING))
    ladder = FakeLadder({SEED: page})
    adapter = InstitutionSiteAdapter(source, ladder=ladder)
    refs = list(adapter.fetch(domains=[SEED]))
    assert refs
    # With max_depth=2 the crawl may visit nav pages, but the page budget is hard.
    assert len(ladder.calls) <= 1 + int(source.params.max_pages_per_domain)


def test_link_scoring_prefers_placement_and_aqar_over_news(adapter) -> None:
    html = (
        '<a href="/news/annual-report-2025.pdf">Annual report</a>'
        '<a href="/files/aqar-2024.pdf">AQAR 2024</a>'
        '<a href="/files/placement-report-2025.pdf">Placement Report</a>'
    )
    refs = adapter.parse_listing(html, base_url="https://example.ac.in/")

    urls = [ref.url for ref in refs]
    assert urls[-1].endswith("annual-report-2025.pdf")
    assert {url.rsplit("/", 1)[-1] for url in urls[:2]} == {
        "aqar-2024.pdf",
        "placement-report-2025.pdf",
    }
    assert refs[0].metadata["link_score"] >= refs[-1].metadata["link_score"]
    # The weights are registry data, not constants in this module.
    assert "link_weights" in adapter.source.params.model_dump(exclude_none=True)


def test_navigation_skips_news_events_and_gallery_pages(adapter) -> None:
    html = (
        '<a href="/about/gallery">Photo Gallery</a>'
        '<a href="/about/news">News</a>'
        '<a href="/about/events">Events</a>'
        '<a href="/naac/ssr">NAAC SSR</a>'
        '<a href="/downloads">Downloads</a>'
    )
    nav = adapter.parse_navigation(html, base_url="https://example.ac.in/")

    assert not any(token in url for url in nav for token in ("gallery", "news", "events"))
    assert nav[0].endswith("/naac/ssr")  # evidence-adjacent sections come first


# ------------------------------------------------------------------- W1: evidence
# targeting (2026-11-18). The measured 50-domain run produced fee_structure 0 /
# seat_matrix 1: the per-domain document cap was spent on SSR/AQAR/NIRF mirrors.
# These tests pin the evidence-type boost table, the administrative-fee negative
# case, the PDF-first budget reserve and the family hints — all offline.


def _refs_by_filename(refs: list[DocumentRef]) -> dict[str, DocumentRef]:
    return {ref.url.rsplit("/", 1)[-1]: ref for ref in refs}


def test_evidence_type_scoring_ranks_seat_and_fee_above_news_and_galleries(adapter) -> None:
    refs = adapter.parse_listing(fixture_text(EVIDENCE_LISTING), base_url=DEMO_SEED)

    assert refs, "the fixture must produce document refs"
    scores = [ref.metadata["link_score"] for ref in refs]
    assert scores == sorted(scores, reverse=True)
    names = _refs_by_filename(refs)
    # Seat and fee structure PDFs outrank everything else on the page.
    top = {ref.url.rsplit("/", 1)[-1] for ref in refs[:2]}
    assert top == {"Fee-Structure-2025-26.pdf", "Seat-Matrix-2025-26.pdf"}
    # News, gallery, tender and staff-circular documents rank last.
    bottom = [ref.url.rsplit("/", 1)[-1] for ref in refs[-4:]]
    assert set(bottom) == {
        "newsletter-january.pdf",
        "annual-day-photos.pdf",
        "tender-notice-laboratory.pdf",
        "staff-circular-duty-roster.pdf",
    }
    for name in (
        "newsletter-january.pdf",
        "annual-day-photos.pdf",
        "tender-notice-laboratory.pdf",
        "staff-circular-duty-roster.pdf",
    ):
        assert (
            names[name].metadata["link_score"] < names["NIRF-2026-Data.pdf"].metadata["link_score"]
        )


def test_admin_fee_order_is_not_a_fee_structure_candidate(adapter) -> None:
    refs = adapter.parse_listing(fixture_text(EVIDENCE_LISTING), base_url=DEMO_SEED)
    admin = _refs_by_filename(refs)[
        "Guidelines-Fee-for-recognition-of-Institution-as-Research-Centre-for-Ph.D-Course.pdf"
    ]

    # Not classified: no family hint, no evidence-type candidacy.
    assert "family" not in admin.metadata
    assert not admin.metadata.get("evidence_types")
    # Not boosted: an untyped document, never ahead of a real fee structure.
    generic = _refs_by_filename(refs)["generic-application-form.pdf"]
    assert admin.metadata["link_score"] == generic.metadata["link_score"]
    assert admin.metadata["link_score"] < 40


def test_seat_and_fee_family_hints_are_discovered_from_anchor_and_filename(adapter) -> None:
    refs = adapter.parse_listing(fixture_text(EVIDENCE_LISTING), base_url=DEMO_SEED)
    names = _refs_by_filename(refs)

    assert names["Fee-Structure-2025-26.pdf"].metadata["family"] == "fee_structure"
    assert names["Seat-Matrix-2025-26.pdf"].metadata["family"] == "seat_matrix"
    # Institution-level reports are hinted into the institution-scoped family
    # (accreditation), never into a programme-scoped one.
    assert names["AQAR-2024-25.pdf"].metadata["family"] == "accreditation"
    assert names["NIRF-2026-Data.pdf"].metadata["family"] == "accreditation"
    # Placement is a programme-scoped family of its own (it used to boost
    # without classifying, so its documents were never extracted as placement).
    assert names["Placement-Report-2024-25.pdf"].metadata["family"] == "placement_report"
    # Types without a declared family boost the queue but never classify.
    assert "family" not in names["Admission-Brochure-2026.pdf"].metadata


def test_registry_declared_family_suppresses_discovery_hints(registry) -> None:
    source = with_params(
        registry.sources.by_id("institution_sites"), extraction_family="placement_report"
    )
    refs = InstitutionSiteAdapter(source).parse_listing(
        fixture_text(EVIDENCE_LISTING), base_url=DEMO_SEED
    )

    assert refs
    assert all("family" not in ref.metadata for ref in refs)


def test_evidence_scoring_table_comes_from_config(registry) -> None:
    source = registry.sources.by_id("institution_sites")
    baseline = InstitutionSiteAdapter(source).parse_listing(
        fixture_text(EVIDENCE_LISTING), base_url=DEMO_SEED
    )
    fee_score = _refs_by_filename(baseline)["Fee-Structure-2025-26.pdf"].metadata["link_score"]
    assert fee_score >= 40  # the configured fee_structure boost is applied

    # Zeroing the fee weight in config drops the fee PDF back to the untyped
    # pack: the table is registry data, not a constant in the adapter.
    demoted = InstitutionSiteAdapter(
        with_params(source, evidence_type_weights={"fee_structure": 0})
    ).parse_listing(fixture_text(EVIDENCE_LISTING), base_url=DEMO_SEED)
    demoted_score = _refs_by_filename(demoted)["Fee-Structure-2025-26.pdf"].metadata["link_score"]
    assert demoted_score < fee_score

    # An added type is data too: a custom hostel fee vocabulary boosts its links.
    custom = InstitutionSiteAdapter(
        with_params(
            source,
            evidence_types={
                "hostel": {
                    "filename": ["(?i)hostel[-_ ]?tariff"],
                }
            },
            evidence_type_weights={"hostel": 60},
        )
    ).parse_listing(fixture_text(EVIDENCE_LISTING), base_url=DEMO_SEED)
    assert custom, "custom evidence types must not break parsing"


def test_default_evidence_table_applies_without_registry_params(registry) -> None:
    source = registry.sources.by_id("institution_sites").model_copy(
        update={"params": type(registry.sources.by_id("institution_sites").params)()}
    )
    html = '<a href="/files/fee/Fee-Structure-2026.pdf">Fee Structure</a>'
    refs = InstitutionSiteAdapter(source).parse_listing(html, base_url=DEMO_SEED)

    assert refs
    assert refs[0].metadata["link_score"] >= 40
    assert refs[0].metadata["family"] == "fee_structure"


def test_pdf_first_reserve_keeps_evidence_documents_within_the_cap(registry) -> None:
    source = with_params(
        registry.sources.by_id("institution_sites"),
        max_documents_per_domain=3,
        pdf_first_reserve_percent=50,
    )
    ladder = FakeLadder({DEMO_SEED: ok_result(DEMO_SEED, fixture_text(EVIDENCE_LISTING))})
    refs = list(InstitutionSiteAdapter(source, ladder=ladder).fetch(domains=[DEMO_SEED]))

    assert len(refs) == 3  # the document cap is respected
    # The reserved share (ceil(3 * 50%) = 2 slots) held only evidence-typed
    # documents, and the best evidence filled the whole cap here. The placement
    # slot is guaranteed: the AQAR/NIRF mirrors would otherwise outrank it.
    assert all(ref.metadata.get("evidence_types") for ref in refs)
    assert {ref.url.rsplit("/", 1)[-1] for ref in refs} == {
        "Fee-Structure-2025-26.pdf",
        "Seat-Matrix-2025-26.pdf",
        "Placement-Report-2024-25.pdf",
    }


def test_pdf_first_reserve_guarantees_placement_and_curriculum_slots(registry) -> None:
    source = with_params(
        registry.sources.by_id("institution_sites"),
        max_documents_per_domain=4,
        pdf_first_reserve_percent=50,
    )
    # Four fee documents outrank the placement/curriculum pair; without the
    # minimum slots the whole cap would be spent on them.
    html = "".join(
        f'<a href="/files/fee/Fee-Structure-{year}.pdf">Fee Structure {year}</a>'
        for year in range(2021, 2025)
    ) + (
        '<a href="/files/placement/Placement-Report-2024-25.pdf">Placement Report</a>'
        '<a href="/files/syllabus/BSc-MLT-Syllabus.pdf">B.Sc. MLT Syllabus</a>'
    )
    ladder = FakeLadder({DEMO_SEED: ok_result(DEMO_SEED, html)})
    refs = list(InstitutionSiteAdapter(source, ladder=ladder).fetch(domains=[DEMO_SEED]))

    assert len(refs) == 4
    names = {ref.url.rsplit("/", 1)[-1] for ref in refs}
    assert {"Placement-Report-2024-25.pdf", "BSc-MLT-Syllabus.pdf"} <= names


def test_curriculum_and_placement_evidence_carry_their_families(adapter) -> None:
    html = (
        '<a href="/files/syllabus/BSc-MLT-Syllabus-2025.pdf">B.Sc. MLT Syllabus</a>'
        '<a href="/files/placement/Placement-Report-2024-25.pdf">Placement Report</a>'
    )
    names = _refs_by_filename(adapter.parse_listing(html, base_url=DEMO_SEED))

    syllabus = names["BSc-MLT-Syllabus-2025.pdf"]
    assert "curriculum" in syllabus.metadata["evidence_types"]
    assert syllabus.metadata["family"] == "curriculum"
    placement = names["Placement-Report-2024-25.pdf"]
    assert "placement" in placement.metadata["evidence_types"]
    assert placement.metadata["family"] == "placement_report"


def test_replacement_is_not_a_placement_document(adapter) -> None:
    html = '<a href="/files/Replacement-Fellowship-Policy.pdf">Replacement Fellowship</a>'
    names = _refs_by_filename(adapter.parse_listing(html, base_url=DEMO_SEED))

    ref = names["Replacement-Fellowship-Policy.pdf"]
    assert "placement" not in (ref.metadata.get("evidence_types") or ())
    assert "family" not in ref.metadata


def test_pdf_first_reserve_caps_non_evidence_documents(registry) -> None:
    source = with_params(
        registry.sources.by_id("institution_sites"),
        max_documents_per_domain=3,
        pdf_first_reserve_percent=50,
        programme_reserve_percent=0,
    )
    html = "".join(f'<a href="/files/news/doc-{i}.pdf">News update {i}</a>' for i in range(5))
    ladder = FakeLadder({DEMO_SEED: ok_result(DEMO_SEED, html)})
    refs = list(InstitutionSiteAdapter(source, ladder=ladder).fetch(domains=[DEMO_SEED]))

    # ceil(3 * 50%) = 2 slots are reserved for evidence; news documents may only
    # fill the remaining one.
    assert len(refs) == 1
    assert all(not ref.metadata.get("evidence_types") for ref in refs)


def test_pdf_first_reserve_zero_disables_the_reserve(registry) -> None:
    source = with_params(
        registry.sources.by_id("institution_sites"),
        max_documents_per_domain=3,
        pdf_first_reserve_percent=0,
        programme_reserve_percent=0,
    )
    html = "".join(f'<a href="/files/news/doc-{i}.pdf">News update {i}</a>' for i in range(5))
    ladder = FakeLadder({DEMO_SEED: ok_result(DEMO_SEED, html)})
    refs = list(InstitutionSiteAdapter(source, ladder=ladder).fetch(domains=[DEMO_SEED]))

    assert len(refs) == 3  # plain top-N behaviour, no reserve


def test_pdf_first_reserve_never_exceeds_the_document_cap(registry) -> None:
    source = with_params(
        registry.sources.by_id("institution_sites"),
        max_documents_per_domain=2,
        pdf_first_reserve_percent=100,
    )
    ladder = FakeLadder({DEMO_SEED: ok_result(DEMO_SEED, fixture_text(EVIDENCE_LISTING))})
    refs = list(InstitutionSiteAdapter(source, ladder=ladder).fetch(domains=[DEMO_SEED]))

    assert len(refs) == 2
    assert all(ref.metadata.get("evidence_types") for ref in refs)


def test_programme_reserve_keeps_mlt_urls_within_the_cap(registry) -> None:
    """MLT-shaped URLs get reserved slots; ordinary documents keep the rest."""
    source = with_params(
        registry.sources.by_id("institution_sites"),
        max_documents_per_domain=5,
        pdf_first_reserve_percent=0,
        programme_reserve_percent=40,
    )
    html = "".join(f'<a href="/files/news/notice-{i}.pdf">Notice {i}</a>' for i in range(6)) + (
        '<a href="/department-of-medical-laboratory-technology/admission.pdf">Admission</a>'
        '<a href="/mlt/bsc-mlt-syllabus.pdf">B.Sc. MLT Syllabus</a>'
    )
    ladder = FakeLadder({DEMO_SEED: ok_result(DEMO_SEED, html)})
    refs = list(InstitutionSiteAdapter(source, ladder=ladder).fetch(domains=[DEMO_SEED]))

    assert len(refs) == 5  # the hard document cap is unchanged
    names = [ref.url.rsplit("/", 1)[-1] for ref in refs]
    assert "admission.pdf" in names
    assert "bsc-mlt-syllabus.pdf" in names
    # The two reserved slots did not starve the ordinary documents.
    assert sum(name.startswith("notice-") for name in names) == 3


def test_programme_reserve_reaches_an_mlt_url_discovered_after_the_cap_filled(
    registry,
) -> None:
    """Streaming must not let early generic PDFs close the programme reserve."""
    source = with_params(
        registry.sources.by_id("institution_sites"),
        max_depth=2,
        max_pages_per_domain=10,
        max_documents_per_domain=3,
        pages_per_cycle=0,
        min_yield_percent=0,
        pdf_first_reserve_percent=0,
        programme_reserve_percent=30,
    )
    seed = "https://mtct.ac.in/"
    index = "https://mtct.ac.in/academics/departments/"
    mlt = "https://mtct.ac.in/mlt/admission.pdf"
    notices = [f"https://mtct.ac.in/files/news/notice-{i}.pdf" for i in range(4)]
    seed_html = "".join(f'<a href="{url}">Notice {i}</a>' for i, url in enumerate(notices))
    seed_html += f'<a href="{index}">Academic Programmes</a>'
    index_html = f'<a href="{mlt}">B.Sc. MLT Admission</a>'
    ladder = FakeLadder(
        {
            seed: ok_result(seed, seed_html),
            index: ok_result(index, index_html),
        }
    )
    refs = list(InstitutionSiteAdapter(source, ladder=ladder).fetch(domains=[seed]))

    assert len(refs) == 3
    assert mlt in {ref.url for ref in refs}


def test_navigation_walks_an_mlt_department_page_before_a_generic_page(registry) -> None:
    source = with_params(
        registry.sources.by_id("institution_sites"),
        max_depth=1,
        max_pages_per_domain=10,
        max_documents_per_domain=0,
        pages_per_cycle=0,
        min_yield_percent=0,
    )
    seed = "https://mtct.ac.in/"
    generic = "https://mtct.ac.in/about/"
    mlt = "https://mtct.ac.in/department-of-medical-laboratory-technology/"
    html = f'<a href="{generic}">About Us</a><a href="{mlt}">Department of MLT</a>'
    ladder = FakeLadder(
        {
            seed: ok_result(seed, html),
            generic: ok_result(generic, "<html><body>No links</body></html>"),
            mlt: ok_result(mlt, "<html><body>No links</body></html>"),
        }
    )

    list(InstitutionSiteAdapter(source, ladder=ladder).fetch(domains=[seed]))

    assert ladder.calls[0] == seed
    assert ladder.calls[1] == mlt


def test_navigation_prefers_evidence_sections(adapter) -> None:
    html = (
        '<a href="/about/">About Us</a>'
        '<a href="/admissions/fee-structure">Fee Structure</a>'
        '<a href="/admissions/seat-matrix">Seat Matrix</a>'
        '<a href="/gallery/">Photo Gallery</a>'
    )
    nav = adapter.parse_navigation(html, base_url=DEMO_SEED)

    assert not any("gallery" in url for url in nav)
    assert nav[0].endswith("/admissions/fee-structure")
    assert any(url.endswith("/admissions/seat-matrix") for url in nav[:2])


# -------------------------------------------------------------- live progress


def test_navigation_walk_orders_by_url_priority_without_starving_low_value(registry) -> None:
    """The BFS walks programme-bearing paths first; low-value pages still get a turn."""
    source = with_params(
        registry.sources.by_id("institution_sites"),
        max_depth=1,
        max_pages_per_domain=10,
        max_documents_per_domain=0,
        pages_per_cycle=0,
        min_yield_percent=0,
    )
    seed = "https://mtct.ac.in/nirf/"
    high = [
        "https://mtct.ac.in/about/admission-notice",
        "https://mtct.ac.in/about/department-list",
    ]
    low = [
        "https://mtct.ac.in/about/grievance-cell",
        "https://mtct.ac.in/about/hostel-rules",
    ]
    html = "".join(f'<a href="{url}">Page</a>' for url in [*low, *high])
    ladder = FakeLadder(
        {
            seed: ok_result(seed, html),
            **{url: ok_result(url, "<html><body>No links</body></html>") for url in [*high, *low]},
        }
    )

    list(InstitutionSiteAdapter(source, ladder=ladder).fetch(domains=[seed]))

    assert ladder.calls[0] == seed
    # Every discovered page is still walked: priority only reorders the queue.
    assert set(ladder.calls[1:]) == set(high + low)
    # The two high-priority pages are walked before either low-value one.
    assert ladder.calls[1:3] == high


def test_fetch_emits_live_adapter_progress_during_the_crawl(registry) -> None:
    """Lines reach the sink from inside the loop, before each fetch returns."""
    source = with_params(
        registry.sources.by_id("institution_sites"),
        max_depth=2,
        max_pages_per_domain=3,
    )
    seed = "https://mtct.ac.in/nirf/"
    second = "https://mtct.ac.in/iqac/"
    pdf = "https://mtct.ac.in/files/nirf-2026.pdf"
    seed_html = f'<a href="{pdf}">NIRF 2026</a><a href="{second}">IQAC</a>'
    lines: list[str] = []
    seen_at_fetch: list[int] = []

    class SlowLadder(FakeLadder):
        def fetch(self, url, **kwargs):
            # The page-attempt line is already in the sink while this call runs.
            seen_at_fetch.append(len(lines))
            return super().fetch(url, **kwargs)

    ladder = SlowLadder(
        {
            seed: ok_result(seed, seed_html),
            second: failed_result(second, status=404, error="http_404"),
        }
    )
    refs = list(
        InstitutionSiteAdapter(source, ladder=ladder).fetch(
            domains=[seed], progress_sink=lines.append
        )
    )

    assert refs and all(ref.url == pdf for ref in refs)
    # Domain line + first page line are present when fetch 1 runs; the refs and
    # second page lines are present when fetch 2 runs (i.e. emitted mid-crawl).
    assert seen_at_fetch == [2, 4]
    assert len(lines) == 5
    parsed = [json.loads(line) for line in lines]
    assert all(
        entry["source"] == "adapter_progress"
        and entry["stage"] == "crawl"
        and entry["event"] == "adapter"
        for entry in parsed
    )
    keys = {
        "adapter.domains",
        "adapter.pages",
        "adapter.refs",
        "adapter.failures",
    }
    assert all(set(entry["counts"]) == keys for entry in parsed)
    assert all(
        isinstance(value, int) and not isinstance(value, bool)
        for entry in parsed
        for value in entry["counts"].values()
    )
    for key in keys:
        values = [entry["counts"][key] for entry in parsed]
        assert values == sorted(values), key  # monotonic across the whole fetch
    assert parsed[-1]["counts"] == {
        "adapter.domains": 1,
        "adapter.pages": 2,
        "adapter.refs": 1,
        "adapter.failures": 1,
    }
    # No URL, anchor text, header or ladder error string reaches the sink.
    joined = "\n".join(lines)
    assert not any(
        token in joined
        for token in (seed, second, pdf, "mtct", "NIRF", "IQAC", "href", "404", "http_404")
    )


def test_naac_certificate_and_ugc_recognition_are_high_weight_evidence(adapter) -> None:
    types = adapter._evidence_types_for(
        "https://demoihs.ac.in/files/NAAC-Certificate-2024.pdf", "NAAC Certificate"
    )
    assert "naac_certificate" in types
    types = adapter._evidence_types_for(
        "https://demoihs.ac.in/files/UGC-2f-12B-approval-letter.pdf", "UGC 12B approval"
    )
    assert "ugc_recognition" in types
    weights = adapter._evidence_type_weights()
    assert weights["naac_certificate"] > weights["institution_report"]
    assert weights["ugc_recognition"] > weights["institution_report"]


def test_naac_certificate_with_a_grade_letter_and_directory_outrank_reports(adapter) -> None:
    """The observed real shape: ``NAAC-A-Certificate-min.pdf`` (A+ grade)."""
    html = (
        '<a href="/wp-content/uploads/2025/11/NAAC-A-Certificate-min.pdf">NAAC Certificate</a>'
        '<a href="/files/naac/NAAC-Accreditation-Status.pdf">NAAC Accreditation Status</a>'
        '<a href="/files/nirf/NIRF-2026-Data.pdf">NIRF 2026 Data</a>'
    )
    names = _refs_by_filename(adapter.parse_listing(html, base_url=DEMO_SEED))

    certificate = names["NAAC-A-Certificate-min.pdf"]
    assert "naac_certificate" in certificate.metadata["evidence_types"]
    assert certificate.metadata["family"] == "accreditation"
    directory = names["NAAC-Accreditation-Status.pdf"]
    assert "naac_directory" in directory.metadata["evidence_types"]
    assert directory.metadata["family"] == "accreditation"
    report = names["NIRF-2026-Data.pdf"]
    assert certificate.metadata["link_score"] > report.metadata["link_score"]
    assert directory.metadata["link_score"] > report.metadata["link_score"]


def test_placement_records_outrank_a_policy_pdf(adapter) -> None:
    html = (
        '<a href="/student-placement-records">Student Placement Records</a>'
        '<a href="/files/placement/Placement-Policy-2024.pdf">Placement Policy</a>'
        '<a href="/files/placement/Placement-Records-2024-25.pdf">Placement Records 2024-25</a>'
        '<a href="/files/nirf/NIRF-2026-Data.pdf">NIRF 2026 Data</a>'
    )
    refs = adapter.parse_listing(html, base_url=DEMO_SEED)
    names = _refs_by_filename(refs)

    records = names["Placement-Records-2024-25.pdf"]
    policy = names["Placement-Policy-2024.pdf"]
    assert "placement_records" in records.metadata["evidence_types"]
    assert records.metadata["family"] == "placement_report"
    assert records.metadata["link_score"] > policy.metadata["link_score"]
    assert records.metadata["link_score"] > names["NIRF-2026-Data.pdf"].metadata["link_score"]
    # The records *page* is navigation (it is crawled, not extracted), but it is
    # the best hop on the page: its HTML tables hold the placed counts.
    nav = adapter.parse_navigation(html, base_url=DEMO_SEED)
    assert nav[0].endswith("/student-placement-records")


def test_programme_page_is_the_best_navigation_hop(adapter) -> None:
    html = (
        '<a href="/about/">About Us</a>'
        '<a href="/academics/programmes-offered">Programmes Offered</a>'
        '<a href="/gallery/">Photo Gallery</a>'
    )
    nav = adapter.parse_navigation(html, base_url=DEMO_SEED)

    assert nav[0].endswith("/academics/programmes-offered")
    assert not any("gallery" in url for url in nav)


def test_aishe_code_link_is_boosted_above_an_untyped_document(adapter) -> None:
    html = (
        '<a href="/files/aishe-code.pdf">AISHE Code</a>'
        '<a href="/files/forms/generic-application-form.pdf">Click here to download</a>'
    )
    names = _refs_by_filename(adapter.parse_listing(html, base_url=DEMO_SEED))

    aishe = names["aishe-code.pdf"]
    assert "aishe_code" in aishe.metadata["evidence_types"]
    assert (
        aishe.metadata["link_score"] > names["generic-application-form.pdf"].metadata["link_score"]
    )


def test_nirf_bracket_id_is_kept_as_an_institute_code(adapter) -> None:
    html = '<a href="/files/nirf/NIRF-2026-Data.pdf">NIRF 2026 Data [IR-E-U-1389]</a>'
    names = _refs_by_filename(adapter.parse_listing(html, base_url=DEMO_SEED))

    ref = names["NIRF-2026-Data.pdf"]
    assert ref.metadata["institute_id"] == "IR-E-U-1389"
    assert ref.metadata["institute_codes"] == ["IR-E-U-1389"]


def test_ugc_recognition_vetoes_an_administrative_recognition_fee(adapter) -> None:
    types = adapter._evidence_types_for(ADMIN_FEE_URL, "Fee for recognition of Institution")
    assert "ugc_recognition" not in types


def test_evidence_type_family_hints_are_accreditation(adapter) -> None:
    table = adapter._evidence_table()
    assert table["naac_certificate"]["family"] == "accreditation"
    assert table["ugc_recognition"]["family"] == "accreditation"


# ---------------------------------------------------------------- durable enumeration


def _cursor_checkpoint(saved: dict[str, dict]) -> object:
    def checkpoint(seed: str, state: dict) -> None:
        saved[seed] = state

    return checkpoint


def test_fetch_resumes_from_cursor_without_refetching_walked_pages(registry) -> None:
    """Cycle 2 continues the BFS: the seed page is fetched exactly once."""
    source = with_params(
        registry.sources.by_id("institution_sites"),
        max_depth=2,
        max_pages_per_domain=10,
        pages_per_cycle=1,
    )
    seed = "https://mtct.ac.in/nirf/"
    second = "https://mtct.ac.in/iqac/"
    pdf_one = "https://mtct.ac.in/files/placement-2025.pdf"
    pdf_two = "https://mtct.ac.in/files/aqar-2025.pdf"
    ladder = FakeLadder(
        {
            seed: ok_result(
                seed, f'<a href="{pdf_one}">Placement report</a><a href="{second}">IQAC</a>'
            ),
            second: ok_result(second, f'<a href="{pdf_two}">AQAR</a>'),
        }
    )
    adapter = InstitutionSiteAdapter(source, ladder=ladder)
    saved: dict[str, dict] = {}
    checkpoint = _cursor_checkpoint(saved)

    first = list(adapter.fetch(domains=[seed], checkpoint=checkpoint))

    assert [ref.url for ref in first] == [pdf_one]
    assert ladder.calls == [seed]
    assert saved[seed]["done"] is False
    assert saved[seed]["pages"] == 1

    second_run = list(
        adapter.fetch(domains=[seed], resume={seed: saved[seed]}, checkpoint=checkpoint)
    )

    # The already-walked seed page is not fetched again; the queued IQAC page is.
    assert ladder.calls == [seed, second]
    assert [ref.url for ref in second_run] == [pdf_two]
    assert saved[seed]["done"] is True
    assert saved[seed]["pages"] == 2


def test_pages_per_cycle_bounds_one_call_across_seeds(registry) -> None:
    """The page cap is shared by every seed of one call, not per seed."""
    source = with_params(
        registry.sources.by_id("institution_sites"),
        max_depth=2,
        max_pages_per_domain=10,
        pages_per_cycle=2,
    )
    first = "https://a.ac.in/"
    second = "https://b.ac.in/"
    ladder = FakeLadder(
        {
            first: ok_result(first, '<a href="/files/one.pdf">Placement</a>'),
            second: ok_result(second, '<a href="/files/two.pdf">Placement</a>'),
        }
    )
    adapter = InstitutionSiteAdapter(source, ladder=ladder)
    saved: dict[str, dict] = {}

    list(adapter.fetch(domains=[first, second], checkpoint=_cursor_checkpoint(saved)))

    assert ladder.calls == [first, second]
    assert saved[first]["done"] is True
    assert saved[second]["done"] is True

    # A cap of one page leaves the second seed untouched (and resumable later).
    capped = with_params(source, pages_per_cycle=1)
    ladder_two = FakeLadder(
        {
            first: ok_result(first, '<a href="/files/one.pdf">Placement</a>'),
            second: ok_result(second, '<a href="/files/two.pdf">Placement</a>'),
        }
    )
    saved_two: dict[str, dict] = {}
    list(
        InstitutionSiteAdapter(capped, ladder=ladder_two).fetch(
            domains=[first, second], checkpoint=_cursor_checkpoint(saved_two)
        )
    )
    assert ladder_two.calls == [first]
    assert saved_two[first]["done"] is True
    assert second not in saved_two


def test_finished_domain_frees_its_slot_for_the_next_in_one_call(registry) -> None:
    """Admission is demand-driven: a short walk leaves budget for the next domain."""
    source = with_params(
        registry.sources.by_id("institution_sites"),
        max_depth=1,
        max_pages_per_domain=5,
        pages_per_cycle=10,
    )
    first = "https://a.ac.in/"
    second = "https://b.ac.in/"
    ladder = FakeLadder(
        {
            first: ok_result(first, '<a href="/files/one.pdf">Placement</a>'),
            second: ok_result(second, '<a href="/files/two.pdf">Placement</a>'),
        }
    )
    offered = iter([(second, {})])

    refs = list(
        InstitutionSiteAdapter(source, ladder=ladder).fetch(
            domains=[first], domain_provider=lambda: next(offered, None)
        )
    )

    # The first walk used one of ten pages and finished; the rest admitted the
    # next queued domain in the same call instead of ending the cycle early.
    assert ladder.calls == [first, second]
    assert [ref.url for ref in refs] == [
        "https://a.ac.in/files/one.pdf",
        "https://b.ac.in/files/two.pdf",
    ]


def test_slow_domain_is_still_bounded_when_more_domains_wait(registry) -> None:
    """max_pages_per_domain still bounds one domain; the rest get the budget."""
    source = with_params(
        registry.sources.by_id("institution_sites"),
        max_depth=5,
        max_pages_per_domain=2,
        pages_per_cycle=10,
    )
    first = "https://a.ac.in/"
    second = "https://b.ac.in/"
    ladder = FakeLadder(
        {
            # An endless navigation chain: only the per-domain cap stops it.
            first: ok_result(first, '<a href="/about-1">About</a>'),
            f"{first}about-1": ok_result(f"{first}about-1", '<a href="/about-2">About</a>'),
            f"{first}about-2": ok_result(f"{first}about-2", '<a href="/about-3">About</a>'),
            second: ok_result(second, '<a href="/files/two.pdf">Placement</a>'),
        }
    )
    offered = iter([(second, {})])

    list(
        InstitutionSiteAdapter(source, ladder=ladder).fetch(
            domains=[first], domain_provider=lambda: next(offered, None)
        )
    )

    # Exactly two pages for the first domain, then the next domain is admitted.
    assert ladder.calls == [first, f"{first}about-1", second]


def test_provider_seed_is_never_walked_twice(registry) -> None:
    """A repeated seed is skipped without spending its page budget again."""
    source = with_params(
        registry.sources.by_id("institution_sites"),
        max_depth=1,
        max_pages_per_domain=5,
        pages_per_cycle=10,
    )
    first = "https://a.ac.in/"
    second = "https://b.ac.in/"
    ladder = FakeLadder(
        {
            first: ok_result(first, '<a href="/files/one.pdf">Placement</a>'),
            second: ok_result(second, '<a href="/files/two.pdf">Placement</a>'),
        }
    )
    offered = iter([(first, {}), (second, {})])

    list(
        InstitutionSiteAdapter(source, ladder=ladder).fetch(
            domains=[first], domain_provider=lambda: next(offered, None)
        )
    )

    assert ladder.calls == [first, second]


def test_cursor_under_different_caps_starts_over(registry) -> None:
    """A saved walk is only resumed under the caps it was walked with."""
    source = with_params(
        registry.sources.by_id("institution_sites"),
        max_depth=2,
        max_pages_per_domain=10,
        pages_per_cycle=1,
    )
    seed = "https://mtct.ac.in/nirf/"
    ladder = FakeLadder({seed: ok_result(seed, '<a href="/files/one.pdf">Placement</a>')})
    adapter = InstitutionSiteAdapter(source, ladder=ladder)
    saved: dict[str, dict] = {}
    list(adapter.fetch(domains=[seed], checkpoint=_cursor_checkpoint(saved)))

    changed = with_params(source, max_pages_per_domain=5)
    ladder_two = FakeLadder({seed: ok_result(seed, '<a href="/files/two.pdf">Placement</a>')})
    refs = list(
        InstitutionSiteAdapter(changed, ladder=ladder_two).fetch(
            domains=[seed], resume={seed: saved[seed]}
        )
    )

    assert ladder_two.calls == [seed]  # a fresh walk, not the stale cursor
    assert [ref.url for ref in refs] == ["https://mtct.ac.in/files/two.pdf"]


def test_document_stays_enqueued_when_the_running_selection_streams_it(registry) -> None:
    """Each ref is yielded when its page is read, under the hard document cap."""
    source = with_params(
        registry.sources.by_id("institution_sites"),
        max_depth=1,
        max_pages_per_domain=10,
        max_documents_per_domain=2,
        pages_per_cycle=10,
    )
    seed = "https://mtct.ac.in/"
    ladder = FakeLadder(
        {
            seed: ok_result(
                seed,
                '<a href="/files/a.pdf">Placement report</a>'
                '<a href="/files/b.pdf">AQAR</a>'
                '<a href="/files/c.pdf">NIRF</a>',
            )
        }
    )
    adapter = InstitutionSiteAdapter(source, ladder=ladder)
    saved: dict[str, dict] = {}

    refs = list(adapter.fetch(domains=[seed], checkpoint=_cursor_checkpoint(saved)))

    assert len(refs) <= 2
    assert saved[seed]["done"] is True


def test_failed_page_is_retried_on_the_next_call(registry) -> None:
    """A transient timeout is not a permanent skip: the cursor keeps it queued."""
    source = with_params(
        registry.sources.by_id("institution_sites"),
        max_depth=1,
        max_pages_per_domain=10,
        pages_per_cycle=1,
    )
    seed = "https://mtct.ac.in/nirf/"
    ladder = FakeLadder({seed: failed_result(seed, status=0, error="timeout")})
    saved: dict[str, dict] = {}

    with pytest.raises(SourceUnavailable):
        list(
            InstitutionSiteAdapter(source, ladder=ladder).fetch(
                domains=[seed], checkpoint=_cursor_checkpoint(saved)
            )
        )

    assert saved[seed]["done"] is False
    # Kept for the next call: moved back into the walk queue, never dropped.
    assert saved[seed]["queue"] == [[0, 0, seed]]
    assert saved[seed]["retry"] == []

    retry_ladder = FakeLadder(
        {seed: ok_result(seed, '<a href="/files/placement.pdf">Placement</a>')}
    )
    refs = list(
        InstitutionSiteAdapter(source, ladder=retry_ladder).fetch(
            domains=[seed], resume={seed: saved[seed]}, checkpoint=_cursor_checkpoint(saved)
        )
    )

    assert retry_ladder.calls == [seed]
    assert [ref.url for ref in refs] == ["https://mtct.ac.in/files/placement.pdf"]
    assert saved[seed]["done"] is True


def test_walk_with_an_empty_queue_is_done(registry) -> None:
    """Nothing left to walk (no retries either) is a finished sweep."""
    source = with_params(
        registry.sources.by_id("institution_sites"),
        max_depth=1,
        max_pages_per_domain=10,
        pages_per_cycle=10,
    )
    seed = "https://mtct.ac.in/"
    ladder = FakeLadder({seed: ok_result(seed, "<html><body>No links</body></html>")})
    saved: dict[str, dict] = {}

    list(
        InstitutionSiteAdapter(source, ladder=ladder).fetch(
            domains=[seed], checkpoint=_cursor_checkpoint(saved)
        )
    )

    assert saved[seed]["queue"] == []
    assert saved[seed]["done"] is True


def test_page_cap_stop_stays_resumable_and_the_resume_walks_on(registry) -> None:
    """A cap stop is not a finished walk: the cursor keeps the queue and resumes.

    The per-domain cap bounds one call. Marking the cursor done when it was
    reached left a done row with a non-empty queue: the domain was parked by
    the recrawl policy and the queued pages were never walked. The resumed call
    gets a fresh cap window instead of stopping before it pops anything.
    """
    source = with_params(
        registry.sources.by_id("institution_sites"),
        max_depth=2,
        max_pages_per_domain=1,
        pages_per_cycle=10,
    )
    seed = "https://mtct.ac.in/"
    second = "https://mtct.ac.in/iqac/"
    pdf = "https://mtct.ac.in/files/aqar-2026.pdf"
    ladder = FakeLadder(
        {
            seed: ok_result(seed, f'<a href="{second}">IQAC</a>'),
            second: ok_result(second, f'<a href="{pdf}">AQAR</a>'),
        }
    )
    adapter = InstitutionSiteAdapter(source, ladder=ladder)
    saved: dict[str, dict] = {}

    list(adapter.fetch(domains=[seed], checkpoint=_cursor_checkpoint(saved)))

    assert saved[seed]["pages"] == 1
    assert saved[seed]["done"] is False
    assert saved[seed]["queue"]  # the unwalked page is still there

    refs = list(
        adapter.fetch(
            domains=[seed],
            resume={seed: saved[seed]},
            checkpoint=_cursor_checkpoint(saved),
        )
    )

    assert ladder.calls == [seed, second]
    assert [ref.url for ref in refs] == [pdf]
    assert saved[seed]["queue"] == []
    assert saved[seed]["done"] is True


# ------------------------------------------------------------ failed-page bounds


def test_a_page_that_keeps_failing_is_dropped_and_the_walk_finishes(registry) -> None:
    """A dead URL is dropped after max_page_attempts, never retried forever.

    drained13s: one failed URL per domain was pushed back into the cursor on
    every cycle, so ``done`` was never true and the same domains held the queue
    head for 13 cycles. The reason stays recorded after the drop.
    """
    source = with_params(
        registry.sources.by_id("institution_sites"),
        max_depth=1,
        max_pages_per_domain=10,
        pages_per_cycle=10,
        max_page_attempts=2,
    )
    seed = "https://mtct.ac.in/nirf/"
    ladder = FakeLadder({seed: failed_result(seed, status=0, error="timeout")})
    adapter = InstitutionSiteAdapter(source, ladder=ladder)
    saved: dict[str, dict] = {}

    for _ in range(2):
        with pytest.raises(SourceUnavailable):
            list(
                adapter.fetch(
                    domains=[seed],
                    resume={seed: saved.get(seed, {})},
                    checkpoint=_cursor_checkpoint(saved),
                )
            )

    assert ladder.calls == [seed, seed]
    assert saved[seed]["done"] is True
    assert saved[seed]["queue"] == []
    failure = saved[seed]["failures"][seed]
    assert failure["attempts"] == 2
    assert failure["reason"] == "unreachable"
    assert failure["dropped"] is True


def test_two_zero_page_walks_finish_a_dead_host(registry) -> None:
    """The retry bound is not the only stop: two dead walks end the domain."""
    source = with_params(
        registry.sources.by_id("institution_sites"),
        max_depth=1,
        max_pages_per_domain=10,
        pages_per_cycle=10,
        max_page_attempts=10,
    )
    seed = "https://mtct.ac.in/nirf/"
    ladder = FakeLadder({seed: failed_result(seed, status=0, error="timeout")})
    adapter = InstitutionSiteAdapter(source, ladder=ladder)
    saved: dict[str, dict] = {}

    for _ in range(2):
        with pytest.raises(SourceUnavailable):
            list(
                adapter.fetch(
                    domains=[seed],
                    resume={seed: saved.get(seed, {})},
                    checkpoint=_cursor_checkpoint(saved),
                )
            )

    assert saved[seed]["done"] is True
    assert saved[seed]["terminal_reason"] == "no_progress"
    # The retried URL was abandoned explicitly, not left in a done queue.
    assert saved[seed]["queue"] == []
    assert saved[seed]["retry"] == []
    assert saved[seed]["abandoned"] == 1


def test_readable_pages_with_failures_and_no_refs_abstains(registry) -> None:
    """A source that read a page but every yielded URL failed is not ok."""
    source = with_params(
        registry.sources.by_id("institution_sites"),
        max_depth=2,
        max_pages_per_domain=10,
        pages_per_cycle=10,
    )
    seed = "https://mtct.ac.in/"
    dead = "https://mtct.ac.in/iqac/"
    ladder = FakeLadder(
        {
            seed: ok_result(seed, '<a href="/iqac/">IQAC</a>'),
            dead: failed_result(dead, status=0, error="timeout"),
        }
    )
    with pytest.raises(SourceUnavailable) as excinfo:
        list(InstitutionSiteAdapter(source, ladder=ladder).fetch(domains=[seed]))

    assert excinfo.value.reason == "unreachable"
    detail = str(excinfo.value)
    assert "institution page(s) were read" in detail
    assert "no matching documents" in detail
    assert "page(s) failed" in detail


# ------------------------------------------------------- URL validation in the walk


@pytest.mark.parametrize(
    ("url", "reason"),
    [
        ("https://mtct.ac.in/files/aqar.pdf", None),
        ("https://stage.mtct.ac.in/iqac/", "non_production_host"),
        ("https://mtct.ac.in/files/https://mtct.ac.in/aqar.pdf", "malformed_embedded_url"),
        ("https://mtct.ac.in/files/\u200bxa.pdf", "malformed_control_char"),
        ("http://[::1/files/x.pdf", "malformed_url"),
        ("https://mtct.ac.in.local/x.pdf", "non_production_host"),
    ],
)
def test_url_problem_classifies_unfetchable_links(adapter, url: str, reason: str | None) -> None:
    assert adapter._url_problem(url) == reason


def test_malformed_and_non_production_links_never_enter_the_cursor(registry) -> None:
    """A URL that cannot be fetched is not worth a queue slot, and its reason is kept."""
    source = with_params(
        registry.sources.by_id("institution_sites"),
        max_depth=2,
        max_pages_per_domain=10,
        pages_per_cycle=10,
    )
    seed = "https://mtct.ac.in/"
    embedded = "https://mtct.ac.in/files/\u200bhttps://mtct.ac.in/aqar.pdf"
    stage = "https://stage.mtct.ac.in/iqac/"
    good = "https://mtct.ac.in/iqac/"
    ladder = FakeLadder(
        {
            seed: ok_result(
                seed,
                f'<a href="{embedded}">AQAR</a>'
                f'<a href="{stage}">IQAC stage</a>'
                f'<a href="{good}">IQAC</a>',
            ),
            good: ok_result(good, '<a href="/files/placement.pdf">Placement</a>'),
        }
    )
    saved: dict[str, dict] = {}

    refs = list(
        InstitutionSiteAdapter(source, ladder=ladder).fetch(
            domains=[seed], checkpoint=_cursor_checkpoint(saved)
        )
    )

    assert refs
    cursor = json.dumps(saved[seed])
    assert "\u200b" not in cursor
    assert "stage.mtct.ac.in" not in cursor
    assert saved[seed]["rejected"] == {
        "malformed_control_char": 1,
        "non_production_host": 1,
    }


def test_non_production_seed_is_never_walked(registry) -> None:
    """A ``stage.`` seed does not resolve: it is dropped before any fetch."""
    source = registry.sources.by_id("institution_sites")
    ladder = FakeLadder({})
    with pytest.raises(SourceUnavailable) as excinfo:
        list(
            InstitutionSiteAdapter(source, ladder=ladder).fetch(
                domains=["https://stage.mtct.ac.in/"]
            )
        )
    assert excinfo.value.reason == "no_domain"
    assert ladder.calls == []
