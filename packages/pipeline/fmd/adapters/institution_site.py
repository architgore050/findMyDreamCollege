"""Institution-site evidence discovery (spec §4.9).

Given a college domain, find the PDFs that actually carry outcomes evidence:
NAAC SSR/AQAR, NIRF-DCS mirrors, annual/IQAC reports, placement reports,
prospectuses, seat matrices and fee structures. This is discovery, not
extraction: the adapter yields ``DocumentRef`` values and never reads a
placement table.

The crawl is bounded by registry parameters (``max_depth``,
``max_pages_per_domain``, ``min_yield_percent``) and stays on one registrable
domain. Login walls, ``javascript:`` anchors, archives and images are hard
skips. robots is enforced by the fetch ladder; a robots refusal is an
abstention, never an empty success.

Evidence targeting (2026-11-18 W1): the scarce budget is the per-domain
document cap, and the measured 50-domain run spent it on accreditation PDFs
while fee/seat-matrix documents scored zero. Three registry-driven mechanisms
fix the ordering and the budget:

* ``evidence_types`` / ``evidence_type_weights`` — a data-driven boost table
  (filename + anchor level) for seat/intake/sanctioned, fee/tuition/hostel/mess,
  prospectus/admission brochure, placement/career, syllabus/curriculum,
  annual report/AQAR/SSR and NIRF links, overridable per deployment. An
  administrative fee URL ("Fee for recognition of Institution as Research
  Centre …") is vetoed by the type's ``negative`` patterns: no boost, no slot
  in the reserved budget, no family.
* ``pdf_first_reserve_percent`` — a share of ``max_documents_per_domain`` is
  reserved for candidate evidence documents, so news/tender/gallery documents
  can only fill the unreserved remainder. ``evidence_min_slots`` guarantees a
  minimum share of that reserve for placement/curriculum documents, so a queue
  crowded with institution-level reports cannot bury them.
* family hints — a seat/fee document recognised at anchor/filename level is
  carried as ``metadata["family"]``; the planner treats it as a *reference*
  hint and a registry-declared ``extraction_family`` always outranks it.

Durable enumeration (migration 0023): the sweep over discovered domains is long
and was all-or-nothing per source. ``fetch`` now streams refs page by page and
checkpoints its per-seed BFS state (priority queue, visited pages, documents,
page count), so a killed crawl stage loses at most the page in flight; the next
cycle resumes from the cursor instead of re-fetching walked listing pages.
``params.pages_per_cycle`` bounds one call so a stage finishes inside its
timeout rather than being killed by it. Seeds are pulled on demand: while the
shared page budget has room, the caller's ``domain_provider`` admits the next
queued domain, so a domain that finishes early frees its share for the next one.
"""

from __future__ import annotations

import heapq
import json
import logging
import math
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass, field
from typing import Any
from urllib.parse import urlsplit

from fmd.adapters.base import BaseAdapter, SourceUnavailable, anchors, resolve
from fmd.adapters.links import (
    LinkDecision,
    classify_link,
    is_rejected_url,
    rank_decisions,
    registry_reject_patterns,
    require_param,
    same_site,
    url_priority,
)
from fmd.discover.base import DocumentRef
from fmd.identifiers import find_nirf_institute_ids
from fmd.net.policy import canonical_url, get_fetch_policy

logger = logging.getLogger(__name__)

#: The only counters a long adapter crawl is allowed to publish. They are plain
#: integers with no URLs, anchor text, headers or ladder error strings, so a
#: progress line can never leak untrusted page content into the event log.
_ADAPTER_PROGRESS_KEYS = (
    "adapter.domains",
    "adapter.pages",
    "adapter.refs",
    "adapter.failures",
)


def _adapter_progress_line(counts: dict[str, int]) -> str:
    """One cumulative, integer-only line for the live pipeline progress parser."""
    payload = {
        "counts": {key: counts.get(key, 0) for key in _ADAPTER_PROGRESS_KEYS},
        "event": "adapter",
        "source": "adapter_progress",
        "stage": "crawl",
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


#: Cursor schema version. Bump when the persisted BFS state shape changes; an
#: older cursor is then discarded and its domain re-walks from the seed.
CURSOR_VERSION = 1

#: Pages one ``fetch()`` call may walk before returning to the crawler
#: (``params.pages_per_cycle``, 0 = unbounded). Together with the per-domain
#: ``max_pages_per_domain`` this bounds a crawl stage, so the stage timeout stays
#: a safety net instead of the normal stop.
DEFAULT_PAGES_PER_CYCLE = 200

#: Failed page attempts one URL may accumulate across walks before it is
#: dropped from the BFS queue (``params.max_page_attempts``). Each attempt is a
#: full fetch-ladder try, so three failures is the point where "transient" stops
#: being plausible. Observed failure it prevents (drained13s): a page that failed
#: on every cycle was pushed back into the queue forever, so the domain's walk
#: never finished and its queue slot never rotated. The reason of every dropped
#: page stays in the cursor's ``failures`` record.
DEFAULT_MAX_PAGE_ATTEMPTS = 3

#: Consecutive walks that read zero pages before the domain is finished as dead.
#: Two walks prove the host is not merely slow once: a single zero-page walk can
#: happen when the shared cycle budget runs out mid-attempt, so the counter only
#: advances when the budget was still available and every attempt failed.
MAX_EMPTY_WALKS = 2

#: Failed crawl turns one domain may accumulate across cycles before the queue
#: parks it as ``skipped`` (``params.max_domain_attempts``). A turn with no new
#: page counts as failed; a turn that reads a page resets the count. This is the
#: queue-level bound (migration 0028) on top of the per-URL retry above: without
#: it a partially walked domain that fails every later page stayed queued and
#: was re-admitted every cycle (drained13t: 4 blocked domains, 6 cycles, 0 refs).
DEFAULT_MAX_DOMAIN_ATTEMPTS = 3

#: Cooldown before a failed domain is admitted again
#: (``params.domain_retry_cooldown_hours``). Transient failures (robots,
#: unreachable, blocked, timeout) come back after it; a 404/410 is terminal at
#: once. The cooldown is persisted on the queue row, so it also holds across
#: runs instead of re-admitting the same blocked domains every cycle.
DEFAULT_DOMAIN_RETRY_COOLDOWN_HOURS = 24.0

#: Host labels that serve a development/preview copy of a site, never the
#: institution's production evidence. Observed (drained13s): a cursor kept a
#: ``stage.phfi.org`` URL that does not resolve, while ``phfi.org`` does.
NON_PRODUCTION_HOST_LABELS = frozenset(
    {
        "dev",
        "develop",
        "development",
        "demo",
        "local",
        "localhost",
        "preprod",
        "preview",
        "sandbox",
        "stage",
        "staging",
        "test",
        "testing",
        "uat",
    }
)
#: Host suffixes that never resolve on the public web (RFC 2606/6761 reserved).
NON_PRODUCTION_HOST_SUFFIXES = (
    ".local",
    ".internal",
    ".invalid",
    ".test",
    ".example",
    ".localhost",
)

#: Characters that make a URL unfetchable: C0/C1 controls, DEL and the
#: zero-width/bidi formatting marks a copy-pasted doubled URL carries.
_UNSAFE_URL_CHARS = re.compile("[\x00-\x1f\x7f-\x9f\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff]")
#: An absolute URL inside another URL's path (``…/https://host/…``) is a
#: copy-paste artifact, not a page: the doubled scheme is never a real path.
_EMBEDDED_URL = re.compile(r"https?://", re.IGNORECASE)


@dataclass
class _PageBudget:
    """Pages shared by every seed of one ``fetch()`` call (0 = unbounded)."""

    limit: int
    used: int = 0

    def available(self) -> bool:
        return self.limit <= 0 or self.used < self.limit

    def take(self) -> None:
        self.used += 1


@dataclass
class _CallStats:
    """What one ``fetch()`` call did, for the honest abstention at its end."""

    pages_read: int = 0
    pages_failed: int = 0
    refs_yielded: int = 0
    first_error: str | None = None
    had_prior_yield: bool = False
    failure_reasons: dict[str, int] = field(default_factory=dict)


def _ref_to_cursor(ref: DocumentRef) -> dict[str, Any]:
    return asdict(ref)


def _ref_from_cursor(
    row: Mapping[str, Any], *, source_id: str, discovery_method: str
) -> DocumentRef:
    data = dict(row)
    data["source_id"] = data.get("source_id") or source_id
    data["discovery_method"] = data.get("discovery_method") or discovery_method
    metadata = data.get("metadata")
    data["metadata"] = dict(metadata) if isinstance(metadata, dict) else {}
    return DocumentRef(**data)


#: Default ordering weights. They exist only to order a crawl queue, and every
#: one of them is overridable from ``params.link_weights`` (invariant 7).
DEFAULT_LINK_WEIGHTS: dict[str, int] = {
    "document": 10,
    "filename_match": 5,
    "anchor_match": 5,
    "navigate": 5,
    "navigate_anchor": 3,
    "navigate_filename": 2,
    "deprioritised": -50,
}

#: Administrative-fee context phrases shared by the seat and fee types. A URL
#: like ``Guidelines-…-Fee-for-recognition-of-Institution-as-Research-Centre…``
#: matches the fee vocabulary but the charge is institution-paid, not a student
#: fee structure: the match is vetoed for that link.
ADMIN_FEE_NEGATIVE_PATTERNS: tuple[str, ...] = (
    r"(?i)fee for recognition",
    r"(?i)recognition of institution",
    r"(?i)research cent(re|er)",
    r"(?i)affiliation fee",
    r"(?i)inspection fee",
    r"(?i)re-?valuation fee",
)

#: Default evidence-type boost table (``params.evidence_types`` overrides or
#: extends it per type). ``filename`` patterns match the link URL, ``anchor``
#: patterns the anchor text, ``hint`` the strong phrases that justify carrying a
#: family hint to the planner, ``negative`` the administrative contexts that
#: veto the type on that link. Boosts order the queue; only a ``family`` value
#: classifies anything.
DEFAULT_EVIDENCE_TYPES: dict[str, dict[str, Any]] = {
    "seat_matrix": {
        "family": "seat_matrix",
        "filename": [
            r"(?i)(seat[-_ ]?matrix|seat[-_ ]?availability)",
            r"(?i)(sanctioned[-_ ]?(intake|strength|seats)|intake[-_ ]?capacity)",
            r"(?i)(\bintake\b|\bseats?\b)",
        ],
        "anchor": [
            r"(?i)(seat matrix|sanctioned intake|intake capacity)",
            r"(?i)(number of seats|seat availability|total seats|\bintake\b)",
        ],
        "hint": [
            r"(?i)(seat[-_ ]?matrix|sanctioned[-_ ]?(intake|strength))",
            r"(?i)(intake[-_ ]?capacity|number of seats|seat availability)",
        ],
        "negative": list(ADMIN_FEE_NEGATIVE_PATTERNS),
    },
    "fee_structure": {
        "family": "fee_structure",
        "filename": [
            r"(?i)(fee[-_ ]?structure|fee[-_ ]?schedule|fee[-_ ]?details)",
            r"(?i)(tuition[-_ ]?fee|hostel[-_ ]?fee|mess[-_ ]?fee)",
            r"(?i)\bfees?\b",
        ],
        "anchor": [
            r"(?i)(fee structure|fee details|fee schedule)",
            r"(?i)(tuition fee|hostel fee|mess fee|fee notification)",
        ],
        "hint": [
            r"(?i)(fee[-_ ]?structure|fee[-_ ]?schedule)",
            r"(?i)(tuition[-_ ]?fee|hostel[-_ ]?fee|mess[-_ ]?fee)",
        ],
        "negative": list(ADMIN_FEE_NEGATIVE_PATTERNS),
    },
    # Certificate/recognition evidence (W-accreditation 2026-12): a NAAC
    # certificate or a UGC 2(f)/12(B) approval letter is primary accreditation
    # evidence and must outrank a 45-point annual report mirror. Both carry the
    # institution-scoped accreditation family, never a programme family.
    "naac_certificate": {
        "family": "accreditation",
        "filename": [
            # "NAAC-A-Certificate-min.pdf": the grade letter sits between the
            # words, so a fixed separator between "naac" and "cert" misses it.
            r"(?i)naac.{0,24}?(?:cert|certificate|grade)",
            r"(?i)(?:grade[-_ ]?sheet|accreditation[-_ ]?certificate)",
        ],
        "anchor": [
            r"(?i)(naac.{0,24}?(?:cert|certificate|grade)|accreditation certificate)",
            r"(?i)(grade sheet|naac grade)",
        ],
        "hint": [
            r"(?i)(naac[-_ ]?(?:cert|certificate|grade))",
            r"(?i)(accreditation[-_ ]?(?:cert|certificate|grade[-_ ]?sheet))",
        ],
    },
    # The NAAC accreditation-status directory (one XLS/PDF listing every
    # accredited institution with CGPA, grade and validity) is institution-level
    # accreditation evidence: it outranks AQAR/SSR mirrors that only describe
    # one institution's self-study.
    "naac_directory": {
        "family": "accreditation",
        "filename": [
            r"(?i)naac[-_ ]?(?:directory|status|accreditation[-_ ]?status)",
            r"(?i)accreditation[-_ ]?(?:directory|status[-_ ]?list)",
        ],
        "anchor": [
            r"(?i)(naac (?:directory|status)|accreditation (?:directory|status))",
            r"(?i)(accredited institutions?|list of accredited)",
        ],
        "hint": [
            r"(?i)(naac[-_ ]?(?:directory|status)|accreditation[-_ ]?(?:directory|status))",
            r"(?i)(accredited institutions?|list of accredited)",
        ],
    },
    "ugc_recognition": {
        "family": "accreditation",
        "filename": [
            r"(?i)(ugc[-_ ]?(?:approval|recognition|letter|status))",
            r"(?i)(?:^|[/_-])(?:12[-_ ]?b|2[-_ ]?f)(?:$|[/_.-])",
            r"(?i)(?:recognition|approval)[-_ ]?(?:letter|certificate|status)",
        ],
        "anchor": [
            r"(?i)(ugc (?:approval|recognition|letter)|12\s*\(?\s*b\s*\)?|2\s*\(?\s*f\s*\)?)",
            r"(?i)(recognition|approval) (?:letter|certificate|status)",
        ],
        "hint": [
            r"(?i)(ugc[-_ ]?(?:approval|recognition|letter)|12[-_ ]?\(?b\)?|2[-_ ]?\(?f\)?)",
            r"(?i)(?:recognition|approval)[-_ ]?(?:letter|certificate|status)",
        ],
        "negative": list(ADMIN_FEE_NEGATIVE_PATTERNS),
    },
    # Institution-level reports (NIRF/AQAR/SSR/IQAC/annual report) are the
    # accreditation family's documents: they describe the institution as a
    # whole, so they must never be hinted into a programme-scoped family. The
    # table order puts them before the programme families so a link that
    # matches both resolves to the institution-scoped hint.
    "institution_report": {
        "family": "accreditation",
        "filename": [r"(?i)(nirf|dcs|aqar|ssr|self[-_ ]?study|iqac|annual[-_ ]?report)"],
        "anchor": [r"(?i)(nirf|dcs|aqar|ssr|self study|iqac|annual report)"],
        "hint": [r"(?i)(aqar|ssr|self[-_ ]?study|iqac|annual[-_ ]?report|nirf)"],
    },
    "prospectus": {
        "filename": [r"(?i)(prospectus|admission[-_ ]?brochure)"],
        "anchor": [r"(?i)(prospectus|admission brochure)"],
    },
    "placement": {
        "family": "placement_report",
        # Left word boundary: "replacement" is not a placement document.
        "filename": [r"(?i)(?<![a-z])placement", r"(?i)(?<![a-z])career"],
        "anchor": [r"(?i)(?<![a-z])placement", r"(?i)(?<![a-z])career"],
        "hint": [
            r"(?i)(placement[-_ ]?(report|cell|record|statistics|data|brochure|policy))",
            r"(?i)(campus[-_ ]?placement|career[-_ ]?(cell|services|guidance))",
        ],
    },
    # Records/statistics outrank a policy note or a one-page update: the
    # measured gap was a domain where the placement-records page existed but
    # the queue spent its slots on policy PDFs. Same family, higher boost.
    "placement_records": {
        "family": "placement_report",
        "filename": [
            r"(?i)placement[-_ ]?(?:record|statistic|data|summary|brochure)",
            r"(?i)student[-_ ]?placement",
        ],
        "anchor": [
            r"(?i)placement[-_ ]?(?:record|statistic|data|summary|brochure)",
            r"(?i)student[-_ ]?placement",
        ],
        "hint": [
            r"(?i)placement[-_ ]?(?:record|statistic|data|summary|brochure)",
        ],
    },
    "curriculum": {
        "family": "curriculum",
        "filename": [
            r"(?i)(syllabus|syllabi|curricul)",
            r"(?i)(course[-_ ]?structure|scheme[-_ ]?of[-_ ]?examination|regulations?)",
        ],
        "anchor": [
            r"(?i)(syllabus|curriculum|course structure|scheme of examination)",
        ],
        "hint": [
            r"(?i)(syllabus|curriculum|course[-_ ]?structure|scheme[-_ ]?examination)",
        ],
    },
    # A "Programmes Offered" / "Courses" page is the index that leads to the
    # syllabus and seat matrix; it was the missing resource on ~11 institutions.
    # It is navigation-grade evidence (boost only, no family): the planner still
    # decides from the page's own text.
    "programme_page": {
        "filename": [
            r"(?i)(programmes?|courses?)[-_ ]?(?:offered|list|details)",
            r"(?i)academic[-_ ]?programmes?",
        ],
        "anchor": [
            r"(?i)(programmes? offered|courses? offered|programme list|academic programmes?)",
            r"(?i)(list of (?:programmes?|courses?))",
        ],
    },
    # MLT / paramedical programme pages: the department, admission and course
    # pages that carry the programme (and its seat matrix). Matching here both
    # classifies such a link as navigable (its anchor often has no generic
    # navigation signal) and lifts it to the front of the BFS queue. The
    # vocabulary is generic health-education vocabulary - never an institution
    # name - and a deployment can extend it from the registry.
    "mlt_programme": {
        "filename": [
            r"(?i)(?:^|[/_.-])(?:b?d?mlt|b?d?mls)(?:$|[/_.-])",
            r"(?i)(medical[-_ ]?lab|laborator(?:y|ies)[-_ ]?tech)",
            r"(?i)(paramed|allied[-_ ]?health)",
        ],
        "anchor": [
            r"(?i)(medical laboratory|lab(?:oratory)? technology|paramedical|allied health)",
            r"(?i)\b(?:b?d?mlt|b?d?mls)\b",
        ],
    },
    # The AISHE code is the institution's national identifier. A page or PDF
    # that prints it is institution-level evidence, not a programme document.
    "aishe_code": {
        "family": "accreditation",
        "filename": [r"(?i)(?<![a-z])aishe"],
        "anchor": [r"(?i)(?<![a-z])aishe"],
        "hint": [r"(?i)aishe[-_ ]?(?:code|directory|report|id)"],
    },
}

#: Default boost per evidence type (``params.evidence_type_weights`` overrides).
#: Placement and curriculum carry programme-level evidence, so they compete
#: with (and here outrank) institution-level SSR/NIRF/annual reports instead of
#: being buried by them.
DEFAULT_EVIDENCE_TYPE_WEIGHTS: dict[str, int] = {
    "seat_matrix": 40,
    "fee_structure": 40,
    "prospectus": 25,
    "institution_report": 25,
    "placement": 30,
    "placement_records": 45,
    "curriculum": 30,
    "programme_page": 35,
    # A programme-bearing MLT/paramedical link outranks the institution-level
    # report mirrors: it is the page the shortlist actually comes from.
    "mlt_programme": 50,
    # Primary accreditation evidence outranks the annual-report mirrors.
    "naac_certificate": 55,
    "naac_directory": 55,
    "ugc_recognition": 45,
    "aishe_code": 35,
}

#: Minimum kept slots per evidence type inside the PDF-first reserve
#: (``params.evidence_min_slots`` overrides). Without this, a domain whose queue
#: is full of SSR/AQAR/NIRF mirrors spends the whole document cap on them and a
#: placement or curriculum document ranked lower is never fetched.
DEFAULT_EVIDENCE_MIN_SLOTS: dict[str, int] = {
    "placement": 1,
    "placement_records": 1,
    "curriculum": 1,
    "naac_certificate": 1,
}


class InstitutionSiteAdapter(BaseAdapter):
    name = "institution_site"

    def __init__(self, source: Any, *, ladder: Any | None = None) -> None:
        super().__init__(source, ladder=ladder)
        self._evidence_cache: dict[str, dict[str, Any]] | None = None

    # ------------------------------------------------------------------ params
    def _weights(self) -> dict[str, int]:
        raw = self.param("link_weights") or {}
        weights = dict(DEFAULT_LINK_WEIGHTS)
        if isinstance(raw, dict):
            for key, value in raw.items():
                try:
                    weights[str(key)] = int(value)
                except (TypeError, ValueError):
                    continue
        return weights

    def _evidence_table(self) -> dict[str, dict[str, Any]]:
        """Compiled evidence-type table: defaults, extended by ``params.evidence_types``.

        A config entry for an existing type overrides that type's pattern lists
        wholesale; an unknown type name is added. ``family`` values the planner
        does not know are dropped later at hint time, never here.
        """
        if self._evidence_cache is not None:
            return self._evidence_cache
        table: dict[str, dict[str, Any]] = {}
        raw = self.param("evidence_types") or {}
        specs: dict[str, Any] = dict(DEFAULT_EVIDENCE_TYPES)
        if isinstance(raw, dict):
            for name, spec in raw.items():
                merged = dict(specs.get(str(name)) or {})
                if isinstance(spec, dict):
                    merged.update(spec)
                specs[str(name)] = merged
        for name, spec in specs.items():
            if not isinstance(spec, dict):
                continue
            table[name] = {
                "family": str(spec["family"]) if spec.get("family") else None,
                "filename": tuple(re.compile(p) for p in (spec.get("filename") or ()) if p),
                "anchor": tuple(re.compile(p) for p in (spec.get("anchor") or ()) if p),
                "hint": tuple(re.compile(p) for p in (spec.get("hint") or ()) if p),
                "negative": tuple(re.compile(p) for p in (spec.get("negative") or ()) if p),
            }
        self._evidence_cache = table
        return table

    def _evidence_type_weights(self) -> dict[str, int]:
        raw = self.param("evidence_type_weights") or {}
        weights = dict(DEFAULT_EVIDENCE_TYPE_WEIGHTS)
        if isinstance(raw, dict):
            for key, value in raw.items():
                try:
                    weights[str(key)] = int(value)
                except (TypeError, ValueError):
                    continue
        return weights

    def _evidence_min_slots(self) -> dict[str, int]:
        """Minimum kept slots per evidence type (``params.evidence_min_slots``)."""
        raw = self.param("evidence_min_slots") or {}
        slots = dict(DEFAULT_EVIDENCE_MIN_SLOTS)
        if isinstance(raw, dict):
            for key, value in raw.items():
                try:
                    slots[str(key)] = max(0, int(value))
                except (TypeError, ValueError):
                    continue
        return slots

    def _evidence_types_for(self, url: str, text: str) -> tuple[str, ...]:
        """Evidence types matching this link, in table order, vetoes applied.

        A type whose ``negative`` patterns match the URL or the anchor is not a
        candidate: no boost, no reserved slot, no family hint. This is what
        keeps an administrative order ("Fee for recognition of Institution as
        Research Centre …") out of the fee_structure lane.
        """
        lowered = (url or "").lower()
        label = text or ""
        # URL slugs separate words with hyphens/underscores; the negative
        # phrases are written in prose ("fee for recognition"), so the veto
        # haystack is separator-normalised like fmd.plan.rules.normalise does.
        veto_haystack = re.sub(r"[-_]+", " ", f"{lowered} {label}")
        matched: list[str] = []
        for name, spec in self._evidence_table().items():
            hit = self._matches(spec["filename"], lowered) or self._matches(spec["anchor"], label)
            if not hit:
                continue
            if self._matches(spec["negative"], veto_haystack):
                continue
            matched.append(name)
        return tuple(matched)

    def _declared_family(self) -> str | None:
        """A registry-declared family is never overridden by a discovery hint."""
        value = self.param("extraction_family")
        if value is None:
            value = getattr(self.source, "extraction_family", None)
        if isinstance(value, str) and value.strip():
            return value.strip()
        return None

    def _family_hint(self, url: str, text: str, types: Iterable[str]) -> str | None:
        """Family discovered at anchor/filename level, or ``None``.

        Only evidence types that declare a ``family`` participate, and only via
        their ``hint`` patterns (the strong phrases — "fee structure", "seat
        matrix" — not the bare boost vocabulary). The planner still treats the
        result as a reference hint: a registry-declared family outranks it.
        """
        if self._declared_family():
            return None
        lowered = (url or "").lower()
        label = text or ""
        for name in types:
            spec = self._evidence_table().get(name)
            if not spec or not spec.get("family"):
                continue
            if self._matches(spec["hint"], f"{lowered} {label}"):
                return str(spec["family"])
        return None

    def _reserve_size(self, max_documents: int) -> int:
        """Reserved document slots for candidate evidence, from config percent.

        ``pdf_first_reserve_percent`` (default 0 = off) is a share of
        ``max_documents_per_domain``; the reserve is the rounded-up share. The
        reserve only gates non-evidence documents, so ``0`` documents found
        never blocks a domain from filling its cap with what it has.
        """
        try:
            percent = float(self.param("pdf_first_reserve_percent", 0) or 0)
        except (TypeError, ValueError):
            percent = 0.0
        percent = min(max(percent, 0.0), 100.0)
        if not max_documents or percent <= 0:
            return 0
        return min(max_documents, math.ceil(max_documents * percent / 100.0))

    def _programme_reserve_size(self, max_documents: int) -> int:
        """Reserved slots for programme-shaped URLs (``programme_reserve_percent``).

        A programme/page URL is one the shared registry URL priority scores above
        neutral (``mlt``, ``medical-lab``, ``paramedical``, ``admission``,
        ``course``, ``department``, ...). These are the pages the shortlist comes
        from, yet a domain's cap is routinely consumed by generic administrative
        PDFs before the BFS reaches them. The reserve is a floor for them, not a
        wall: the rest of the cap stays open to every other document.
        """
        try:
            percent = float(self.param("programme_reserve_percent", 0) or 0)
        except (TypeError, ValueError):
            percent = 0.0
        percent = min(max(percent, 0.0), 100.0)
        if not max_documents or percent <= 0:
            return 0
        return min(max_documents, math.ceil(max_documents * percent / 100.0))

    def _deprioritise_patterns(self) -> list[re.Pattern[str]]:
        values = self.param("deprioritise_patterns") or ()
        if isinstance(values, str):
            values = (values,)
        return [re.compile(value) for value in values if value]

    def _reject_patterns(self) -> tuple[str, ...]:
        """Registry reject patterns: per-source first, global registry second."""
        raw = self.param("url_reject_patterns") or ()
        if isinstance(raw, str):
            raw = (raw,)
        return tuple(str(value) for value in raw if value) + registry_reject_patterns()

    @staticmethod
    def _matches(patterns: Iterable[re.Pattern[str]], value: str) -> bool:
        return any(pattern.search(value) for pattern in patterns)

    def _score(self, decision: LinkDecision) -> int:
        """Config-weighted score for one classified link.

        The classification gate (document vs navigation) is shared with the
        other adapters; this method only decides *order*. A news/events/gallery
        page is pushed to the back of the queue and can never outrank a
        placement/AQAR/SSR/seat-matrix/fee-structure link.
        """
        weights = self._weights()
        filename_patterns = [
            re.compile(pattern) for pattern in (self.param("document_filename_patterns") or ())
        ]
        anchor_patterns = [re.compile(p) for p in (self.param("anchor_patterns") or ())]
        filename_match = self._matches(filename_patterns, decision.url.lower())
        anchor_match = self._matches(anchor_patterns, decision.text)
        if decision.kind == "document":
            score = weights["document"]
            score += weights["filename_match"] if filename_match else 0
            score += weights["anchor_match"] if anchor_match else 0
        else:
            score = weights["navigate"]
            score += weights["navigate_anchor"] if anchor_match else 0
            score += weights["navigate_filename"] if filename_match else 0
        evidence_weights = self._evidence_type_weights()
        for name in self._evidence_types_for(decision.url, decision.text):
            score += evidence_weights.get(name, 0)
        if self._matches(self._deprioritise_patterns(), f"{decision.url} {decision.text}"):
            score += weights["deprioritised"]
        return score

    def _decisions(
        self,
        text: str,
        *,
        base_url: str,
        rejected: dict[str, int] | None = None,
    ) -> list[LinkDecision]:
        decisions: list[LinkDecision] = []
        seen: set[str] = set()
        reject = self._reject_patterns()
        for href, label in anchors(text):
            try:
                # urllib raises on malformed authorities (for example an
                # unmatched IPv6 bracket), including inside classify_link.
                parts = urlsplit(href)
                if (parts.scheme and not parts.netloc) or (parts.netloc and not parts.hostname):
                    logger.debug("Skipping institution link without a host: %r", href)
                    continue
                # Accessing port validates values that urlsplit leaves lazy.
                _ = parts.port

                decision = self._classify(href, label)
                if decision is None:
                    continue
                url = resolve(base_url, decision.url)
                if is_rejected_url(url, reject):
                    # The resolved form can expose a placeholder that a
                    # relative href hid; never spend a hop on it.
                    continue
                parts = urlsplit(url)
                if parts.scheme not in ("http", "https") or not parts.hostname:
                    logger.debug("Skipping institution link without an HTTP host: %r", href)
                    continue
                _ = parts.port
                on_site = same_site(base_url, url)
            except ValueError as exc:
                # A single bad href must not abort discovery for the source.
                logger.debug("Skipping malformed institution link %r: %s", href, exc)
                continue
            problem = self._url_problem(url)
            if problem is not None:
                # Never spend a queue slot on a URL that cannot be fetched:
                # it would retry forever and hold this domain's walk open.
                if rejected is not None:
                    rejected[problem] = rejected.get(problem, 0) + 1
                logger.debug("Skipping institution link %r: %s", url, problem)
                continue
            if url in seen or not on_site:
                continue
            seen.add(url)
            score = self._score(decision)
            if decision.kind == "navigate" and self._matches(
                self._deprioritise_patterns(), f"{url} {decision.text}"
            ):
                # Do not spend a navigation hop on news/events/gallery/admission
                # brochure pages. A document is never dropped here: a potential
                # evidence PDF is only ranked last.
                continue
            decisions.append(
                LinkDecision(url, decision.text, decision.kind, score, decision.reason)
            )
        return rank_decisions(decisions)

    @staticmethod
    def _url_problem(url: str) -> str | None:
        """Why ``url`` must not enter the walk, or ``None`` when it may.

        A URL that cannot be fetched is worse than no URL: queued once, it is
        retried every cycle and keeps its domain's cursor open (drained13s: a
        zero-width-space href with a second absolute URL inside the path, and a
        ``stage.`` host that does not resolve). The reason is a stable token so
        it can be counted in the cursor and logged without leaking the URL.
        """
        value = (url or "").strip()
        if not value:
            return "empty"
        if _UNSAFE_URL_CHARS.search(value):
            return "malformed_control_char"
        try:
            parts = urlsplit(value)
            _ = parts.port
        except ValueError:
            return "malformed_url"
        if parts.scheme not in ("http", "https") or not parts.hostname:
            return "malformed_url"
        if _EMBEDDED_URL.search(parts.path):
            return "malformed_embedded_url"
        host = parts.hostname.lower().rstrip(".")
        labels = host.split(".")
        if any(label in NON_PRODUCTION_HOST_LABELS for label in labels) or host.endswith(
            NON_PRODUCTION_HOST_SUFFIXES
        ):
            return "non_production_host"
        return None

    def _seeds(self, domains: Iterable[str] | None = None) -> list[str]:
        candidates: list[str] = list(domains or [])
        if not candidates:
            candidates = list(self.param("domains") or [])
        if not candidates:
            candidates = list(getattr(self.source, "seeds", None) or [])
        base = getattr(self.source, "base_url", None)
        if not candidates and base:
            candidates = [str(base)]
        seeds: list[str] = []
        prefer_https = get_fetch_policy().canonicalise_https
        for candidate in candidates:
            value = str(candidate).strip()
            if not value:
                continue
            if not value.startswith(("http://", "https://")):
                value = f"https://{value.lstrip('/')}"
            # Lowercase host, strip userinfo/trailing dot, upgrade http→https
            # per registry. This is what the robots origin is derived from.
            value = canonical_url(value, prefer_https=prefer_https)
            problem = self._url_problem(value)
            if problem is not None:
                # A seed is the same kind of URL as a discovered one: a
                # malformed or non-production host is never walked.
                logger.warning("Skipping institution seed %r: %s", value, problem)
                continue
            seeds.append(value)
        return seeds

    def _classify(self, href: str, text: str) -> LinkDecision | None:
        # The evidence-type vocabulary participates in *classification* too: a
        # "/admissions/fee-structure" page carries no generic navigation signal,
        # so without its patterns the link would be dropped before scoring.
        types = self._evidence_table()
        document_patterns = tuple(self.param("document_filename_patterns") or ()) + tuple(
            pattern.pattern for spec in types.values() for pattern in spec["filename"]
        )
        anchor_patterns = tuple(self.param("anchor_patterns") or ()) + tuple(
            pattern.pattern for spec in types.values() for pattern in spec["anchor"]
        )
        return classify_link(
            href,
            text,
            document_extensions=tuple(self.param("document_extensions") or (".pdf",)),
            page_extensions=tuple(self.param("page_extensions") or (".html", ".htm", ".php")),
            document_patterns=document_patterns,
            anchor_patterns=anchor_patterns,
            navigate_patterns=tuple(self.param("navigate_patterns") or ()),
            skip_patterns=tuple(self.param("skip_patterns") or ()),
            reject_patterns=self._reject_patterns(),
        )

    def _bounded_int(self, key: str, default: int) -> int:
        raw = self.param(key, default)
        try:
            value = int(raw)
        except (TypeError, ValueError) as exc:
            raise SourceUnavailable(
                "invalid_registry_param",
                detail=f"{self.source_id} params.{key} must be an integer",
            ) from exc
        return max(0, value)

    # ---------------------------------------------------------------- parsing
    def parse_listing(
        self,
        text: str,
        *,
        base_url: str | None = None,
        rejected: dict[str, int] | None = None,
    ) -> list[DocumentRef]:
        """Return only document refs, best-scoring first (pure, offline-testable).

        Each ref carries its matched evidence types and, when a seat/fee family
        was recognised at anchor/filename level, the ``family`` hint the frontier
        persists as ``extraction_family`` for the planner.

        ``rejected`` optionally collects the count of dropped URLs per reason
        (malformed, non-production host): a URL that cannot be fetched never
        becomes a ref, and the caller keeps the reason.
        """
        base = base_url or (self._seeds() or [""])[0]
        refs: list[DocumentRef] = []
        for decision in self._decisions(text, base_url=base, rejected=rejected):
            if decision.kind != "document":
                continue
            types = self._evidence_types_for(decision.url, decision.text)
            metadata: dict[str, Any] = {
                "anchor_text": decision.text,
                "link_score": decision.score,
                "match_reason": decision.reason,
                "found_on": base,
            }
            # A bracketed NIRF institute id printed beside the link is an
            # institute-code candidate (``[IR-E-U-1389]``), never an AISHE code:
            # its ``U-1389`` tail is a ranking serial. Kept as provenance on the
            # ref so a later join can use the stable NIRF key.
            institute_ids = find_nirf_institute_ids(f"{decision.text} {decision.url}")
            if institute_ids:
                metadata["institute_codes"] = institute_ids
                if len(institute_ids) == 1:
                    metadata["institute_id"] = institute_ids[0]
            if types:
                metadata["evidence_types"] = list(types)
            hint = self._family_hint(decision.url, decision.text, types)
            if hint:
                metadata["family"] = hint
            refs.append(self.ref(decision.url, metadata=metadata, priority=decision.score))
        return refs

    def parse_navigation(
        self, text: str, *, base_url: str, rejected: dict[str, int] | None = None
    ) -> list[str]:
        """Return bounded-crawl candidates on the same registrable domain."""
        return [
            decision.url
            for decision in self._navigation_decisions(text, base_url=base_url, rejected=rejected)
        ]

    def _navigation_decisions(
        self,
        text: str,
        *,
        base_url: str,
        rejected: dict[str, int] | None = None,
    ) -> list[LinkDecision]:
        return [
            decision
            for decision in self._decisions(text, base_url=base_url, rejected=rejected)
            if decision.kind == "navigate"
        ]

    # ------------------------------------------------------------------ crawl
    def _cursor_caps(self) -> dict[str, int]:
        """The per-domain caps a cursor was walked under.

        A cursor saved under different caps is not resumed: the walk's visited
        set and page count answer a different question after a cap change, and
        silently continuing would mix two policies in one domain record.
        """
        return {
            "max_depth": self._bounded_int("max_depth", 2),
            "max_pages_per_domain": self._bounded_int("max_pages_per_domain", 200),
            # The document cap shapes which refs were already streamed; a
            # changed cap makes the saved ``yielded`` set a different promise.
            "max_documents_per_domain": self._bounded_int("max_documents_per_domain", 0),
        }

    def _cursor_state(self, saved: Any, *, seed: str) -> dict[str, Any]:
        """Fresh BFS state, or the saved one when it is resumable as-is."""
        caps = self._cursor_caps()
        state: dict[str, Any] = {
            "version": CURSOR_VERSION,
            "seed": seed,
            "caps": caps,
            "queue": [[0, 0, seed]],
            "retry": [],
            "visited": [seed],
            "docs": {},
            "yielded": [],
            "pages": 0,
            "first_error": None,
            "fetched_any": False,
            "done": False,
            # Terminal reason of a finished walk: ``yield_stop``, ``queue_exhausted``
            # or ``no_progress`` (the host failed every attempted page).
            "terminal_reason": None,
            # url -> {attempts, reason, dropped}: every failed page's reason is
            # kept so the cause survives the cycle that recorded it.
            "failures": {},
            # Consecutive walks that read no page while the budget was available.
            "empty_walks": 0,
            # Discovered URLs dropped before the walk, by reason.
            "rejected": {},
        }
        if not isinstance(saved, Mapping):
            return state
        if saved.get("version") != CURSOR_VERSION or saved.get("caps") != caps or saved.get("done"):
            # A done cursor belongs to a finished sweep; a recrawl starts over.
            return state
        for key in state:
            if key in saved:
                state[key] = saved[key]
        return state

    def _stream_selection(
        self,
        docs: dict[str, DocumentRef],
        yielded: set[str],
        max_documents: int,
    ) -> Iterable[DocumentRef]:
        """Refs worth enqueuing now, under the same order and reserve as the trim.

        ``_apply_pdf_first_reserve`` normally runs once after the BFS. Streaming
        cannot wait for that: refs must reach the frontier while the walk is
        still running, or a kill loses them. The selection is therefore
        recomputed after every page over what has been discovered so far, and
        only refs that enter it are yielded. A ref yielded early that a later
        page displaces stays enqueued (the frontier dedupes by URL); the hard
        cap does not move: once ``max_documents`` refs were yielded, none more.
        """
        if max_documents and len(yielded) >= max_documents:
            return
        ordered = sorted(docs.values(), key=lambda ref: (-ref.priority, ref.url))
        if max_documents:
            ordered = self._apply_pdf_first_reserve(ordered, max_documents)
        for ref in ordered:
            if ref.url in yielded:
                continue
            if max_documents and len(yielded) >= max_documents:
                return
            yield ref

    def _crawl_stream(
        self,
        seed: str,
        *,
        state: dict[str, Any],
        budget: _PageBudget,
        stats: _CallStats,
        progress_sink: Callable[[str], None] | None = None,
        checkpoint: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> Iterable[DocumentRef]:
        """Walk one seed, yielding refs as pages are read and checkpointing state.

        The BFS state lives in ``state`` (a mapping the caller also persists), so
        a resumed call skips every already-visited page: the priority queue only
        holds pages that were not walked yet. ``checkpoint(seed, state)`` runs
        after each fully processed page; a kill loses at most the page in flight,
        and its refs are re-discovered on the next walk (the frontier enqueue is
        idempotent by URL).

        A failed page is retried across calls, bounded by ``max_page_attempts``;
        a walk that reads nothing twice in a row finishes as ``no_progress`` so a
        dead host can never hold the domain open forever.
        """
        max_depth = self._bounded_int("max_depth", 2)
        max_pages = self._bounded_int("max_pages_per_domain", 200)
        max_documents = self._bounded_int("max_documents_per_domain", 0)
        yield_check_after = self._bounded_int("yield_check_after", 25)
        max_attempts = self._bounded_int("max_page_attempts", DEFAULT_MAX_PAGE_ATTEMPTS)
        if max_attempts < 1:
            raise SourceUnavailable(
                "invalid_registry_param",
                detail=f"{self.source_id} params.max_page_attempts must be >= 1",
            )
        try:
            min_yield = float(self.param("min_yield_percent", 2.0) or 2.0)
        except (TypeError, ValueError):
            min_yield = 2.0

        queue = [(int(row[0]), int(row[1]), str(row[2])) for row in state.get("queue") or ()]
        heapq.heapify(queue)
        visited = {str(url) for url in state.get("visited") or ()}
        docs = {
            str(url): _ref_from_cursor(row, source_id=self.source_id, discovery_method=self.name)
            for url, row in (state.get("docs") or {}).items()
        }
        yielded = {str(url) for url in state.get("yielded") or ()}
        # Pages that failed in an earlier call are retried next time: a transient
        # timeout must not silently drop a page for the life of the sweep. The
        # retry is bounded: ``failures`` counts attempts per URL, and a page at
        # ``max_page_attempts`` is dropped with its reason instead of being
        # pushed back forever (which kept the walk open for good).
        retry = [(int(row[0]), int(row[1]), str(row[2])) for row in state.get("retry") or ()]
        failures = {
            str(url): dict(row)
            for url, row in (state.get("failures") or {}).items()
            if isinstance(row, Mapping)
        }
        pages = int(state.get("pages") or 0)
        # ``max_pages_per_domain`` bounds one call's walk, not the whole sweep:
        # ``pages`` is cumulative in the cursor for the record, while ``walked``
        # starts at zero every call. A cap stop is therefore resumable - the
        # next call gets a fresh cap window and keeps walking the saved queue -
        # instead of a cursor that says "resume me" and then walks nothing.
        walked = 0
        attempted = 0
        empty_walks = int(state.get("empty_walks") or 0)
        abandoned = int(state.get("abandoned") or 0)
        rejected = {str(reason): int(n) for reason, n in (state.get("rejected") or {}).items()}
        first_error = state.get("first_error")
        fetched_any = bool(state.get("fetched_any"))
        if yielded:
            stats.had_prior_yield = True

        def snapshot(*, done: bool, terminal_reason: str | None = None) -> dict[str, Any]:
            state.update(
                {
                    "queue": [[score, depth, url] for score, depth, url in queue],
                    "retry": [[score, depth, url] for score, depth, url in retry],
                    "visited": sorted(visited),
                    "docs": {url: _ref_to_cursor(ref) for url, ref in docs.items()},
                    "yielded": sorted(yielded),
                    "pages": pages,
                    "first_error": first_error,
                    "fetched_any": fetched_any,
                    "failures": {url: dict(row) for url, row in failures.items()},
                    "empty_walks": empty_walks,
                    "abandoned": abandoned,
                    "rejected": dict(rejected),
                    "terminal_reason": terminal_reason,
                    "done": done,
                }
            )
            return state

        yield_stopped = False
        while queue and walked < max_pages and budget.available():
            _score, depth, url = heapq.heappop(queue)
            # The cycle budget counts attempts, not only successes: a page that
            # times out still costs wall time, and the stage cap exists to bound
            # wall time.
            budget.take()
            attempted += 1
            # Report the attempt *before* the network call so a long fetch is
            # visible in the live view while it is still in flight.
            if progress_sink is not None:
                progress_sink("adapter.pages")
            try:
                text = self.fetch_text(url)
            except SourceUnavailable as exc:
                if progress_sink is not None:
                    progress_sink("adapter.failures")
                stats.pages_failed += 1
                stats.failure_reasons[exc.reason] = stats.failure_reasons.get(exc.reason, 0) + 1
                if first_error is None:
                    # Recorded even after readable pages: a source that read
                    # something and still yielded nothing must abstain with the
                    # real reason, not report a clean empty success.
                    first_error = exc.reason
                    stats.first_error = exc.reason
                row = failures.setdefault(url, {"url": url, "attempts": 0, "reason": exc.reason})
                row["attempts"] = int(row.get("attempts") or 0) + 1
                row["reason"] = exc.reason
                if row["attempts"] >= max_attempts:
                    row["dropped"] = True
                    logger.info(
                        "institution page dropped after %d attempt(s): seed=%s reason=%s",
                        row["attempts"],
                        seed,
                        exc.reason,
                    )
                elif all(entry_url != url for _s, _d, entry_url in retry):
                    retry.append((_score, depth, url))
                continue
            fetched_any = True
            failures.pop(url, None)
            pages += 1
            walked += 1
            stats.pages_read += 1

            # Collect every document the page links. The running selection
            # below streams the ones the final trim would keep; stopping at N
            # during the BFS would let a generic homepage PDF end the crawl
            # before the NAAC/IQAC page is ever visited.
            for ref in self.parse_listing(text, base_url=url, rejected=rejected):
                if ref.url in docs:
                    continue
                docs[ref.url] = ref
                if progress_sink is not None:
                    progress_sink("adapter.refs")

            if depth < max_depth:
                # ``rejected`` is counted once per page, in the listing pass
                # above: both passes classify the same anchors, so counting in
                # both would double every rejection.
                for decision in self._navigation_decisions(text, base_url=url):
                    if decision.url in visited:
                        continue
                    visited.add(decision.url)
                    # The shared URL priority reorders the walk before it spends
                    # the page budget: programme-bearing paths first, known
                    # non-evidence pages last. The heap keeps every URL, so a
                    # low-priority page is delayed, never starved.
                    heapq.heappush(
                        queue,
                        (
                            -(decision.score + url_priority(decision.url)),
                            depth + 1,
                            decision.url,
                        ),
                    )

            for ref in self._stream_selection(docs, yielded, max_documents):
                yielded.add(ref.url)
                stats.refs_yielded += 1
                yield ref

            # Yield stop rule: a domain that returns almost no documents after a
            # fair sample is not worth the remaining budget (spec §4.9).
            if (
                pages >= yield_check_after
                and min_yield > 0
                and 100.0 * len(docs) / pages < min_yield
            ):
                yield_stopped = True
                break

            if checkpoint is not None:
                checkpoint(seed, snapshot(done=False))

        # Failed pages go back to the front of the next walk (never the same
        # call: that would spin on a dead host), bounded by ``max_page_attempts``.
        # ``done`` means the walk is finished: nothing is left in the queue
        # (retries included), the yield rule stopped it for good, or the host
        # proved dead (``no_progress``). A page-cap or cycle-budget stop keeps
        # the cursor resumable instead of parking a half-walked domain as done;
        # a done cursor with a queue is resumed by nothing.
        if not queue and retry:
            for row in retry:
                heapq.heappush(queue, row)
            retry.clear()
        done = yield_stopped or not queue
        terminal_reason: str | None = None
        if done and walked == 0 and attempted and failures:
            terminal_reason = "no_progress"
        elif done:
            terminal_reason = "yield_stop" if yield_stopped else "queue_exhausted"
        # Two consecutive zero-page walks finish a dead host. Without this the
        # retry bound alone costs one cycle per queued URL while the domain
        # stays at the queue head; the remaining queue is abandoned explicitly
        # (counted), not silently.
        zero_progress = attempted > 0 and walked == 0 and budget.available()
        empty_walks = empty_walks + 1 if zero_progress else 0
        if not done and empty_walks >= MAX_EMPTY_WALKS:
            done = True
            terminal_reason = "no_progress"
            abandoned += len(queue) + len(retry)
            queue.clear()
            retry.clear()
        if checkpoint is not None:
            checkpoint(seed, snapshot(done=done, terminal_reason=terminal_reason))

    def _apply_pdf_first_reserve(
        self, refs: list[DocumentRef], max_documents: int
    ) -> list[DocumentRef]:
        """Trim to the document cap, reserving shares for candidate evidence.

        ``pdf_first_reserve_percent`` of ``max_documents_per_domain`` may only be
        filled by evidence-typed documents (a link whose seat/fee/prospectus/
        placement/curriculum/NIRF vocabulary matched, vetoes applied). News,
        tender, gallery and untitled documents can only fill the unreserved
        remainder — they never consume the reserve. Evidence documents keep
        normal order; unused reserved capacity simply goes unfilled by
        non-evidence documents.

        ``evidence_min_slots`` guarantees that a domain whose queue is crowded
        with institution-level reports still keeps at least N placement /
        curriculum documents: those slots are taken from the reserve before
        the normal order fills the cap.

        ``programme_reserve_percent`` adds a second floor, for URLs the shared
        registry URL priority scores high (MLT/paramedical/admission/course
        paths). It is taken out of the cap *before* ordinary documents, so a
        queue of generic administrative PDFs cannot consume the slots that a
        later-discovered programme page needs. Non-programme documents keep
        the remainder: priority reorders, it never starves.
        """
        if not max_documents:
            return refs
        reserve = self._reserve_size(max_documents)
        programme_reserve = min(
            self._programme_reserve_size(max_documents), max(0, max_documents - reserve)
        )
        if reserve <= 0 and programme_reserve <= 0:
            return refs[:max_documents]
        other_cap = max(0, max_documents - reserve - programme_reserve)
        guaranteed: set[str] = set()
        slot_budget = min(reserve, max_documents)
        for name, minimum in self._evidence_min_slots().items():
            picked = 0
            for ref in refs:
                if picked >= minimum or len(guaranteed) >= slot_budget:
                    break
                if ref.url in guaranteed:
                    continue
                if name in (ref.metadata.get("evidence_types") or ()):
                    guaranteed.add(ref.url)
                    picked += 1
        kept: list[str] = list(guaranteed)
        # Programme floor: high registry URL priority first, before the generic
        # evidence fill, so the reserve is not re-taken by SSR/AQAR mirrors.
        programme_kept = 0
        for ref in refs:
            if programme_kept >= programme_reserve or len(kept) >= max_documents:
                break
            if ref.url in guaranteed:
                continue
            if url_priority(ref.url) > 0:
                kept.append(ref.url)
                programme_kept += 1
        others_admitted = 0
        for ref in refs:
            if len(kept) >= max_documents:
                break
            if ref.url in kept:
                continue
            if ref.metadata.get("evidence_types"):
                kept.append(ref.url)
            elif others_admitted < other_cap:
                kept.append(ref.url)
                others_admitted += 1
        keep = set(kept)
        return [ref for ref in refs if ref.url in keep]

    def fetch(
        self,
        *,
        domains: Iterable[str] | None = None,
        progress_sink: Callable[[str], None] | None = None,
        resume: Mapping[str, Any] | None = None,
        checkpoint: Callable[[str, dict[str, Any]], None] | None = None,
        domain_provider: Callable[[], tuple[str, Mapping[str, Any]] | None] | None = None,
    ) -> Iterable[DocumentRef]:
        """Stream refs, resuming each seed from its durable cursor.

        ``resume`` maps a canonical seed URL (the form ``_seeds`` returns) to
        the BFS state saved by a previous call and ``checkpoint(seed, state)``
        persists it after every walked page. Both are optional so the adapter
        still works standalone (tests, CLI probing): the walk then simply starts
        from the seed and keeps nothing between calls.

        ``domain_provider`` is the caller's admission hook: while the shared
        page budget has room it is asked for the next ``(seed, resume_state)``
        and the walk continues with that domain. It returns ``None`` when the
        backlog is exhausted. A seed is never walked twice in one call, so a
        provider that repeats one cannot double-spend the budget on it.

        One call is bounded by ``params.pages_per_cycle`` pages (0 =
        unbounded), shared across seeds, and by ``max_pages_per_domain`` per
        seed. The caller owns the cursor store; this adapter never touches a
        database.
        """
        if getattr(self.source, "abstain", False):
            raise SourceUnavailable("abstained", detail="source is marked abstain in the registry")
        seeds = self._seeds(domains)
        if not seeds and domain_provider is None:
            raise SourceUnavailable(
                "no_domain",
                detail=(
                    f"{self.source_id} has no institution domain; pass the discovered "
                    "domains at runtime (params.domains or the domains= argument)"
                ),
            )
        for key in ("max_depth", "max_pages_per_domain"):
            require_param(self.param(key), name=key, source_id=self.source_id)

        resume_map = {
            str(seed): dict(state)
            for seed, state in (resume or {}).items()
            if isinstance(state, Mapping)
        }
        budget = _PageBudget(self._bounded_int("pages_per_cycle", DEFAULT_PAGES_PER_CYCLE))

        # One cumulative counter set for the whole fetch, shared across seeds.
        # Only integers travel to the sink; the sink owns the destination, so no
        # URL, anchor text, header or ladder error string can reach the log.
        counts = dict.fromkeys(_ADAPTER_PROGRESS_KEYS, 0)
        emitted: dict[str, int] = {}

        def bump(key: str) -> None:
            """Advance one counter and emit a line only when a counter changed."""
            if progress_sink is None:
                return
            counts[key] += 1
            if emitted == counts:
                return
            progress_sink(_adapter_progress_line(counts))
            emitted.update(counts)

        stats = _CallStats()
        walked: set[str] = set()
        seed_iter = iter(seeds)
        prefer_https = get_fetch_policy().canonicalise_https
        while budget.available():
            seed = next(seed_iter, None)
            state: Mapping[str, Any] | None = None
            if seed is None:
                if domain_provider is None:
                    break
                provided = domain_provider()
                if provided is None:
                    break
                seed, state = provided
            seed = canonical_url(str(seed), prefer_https=prefer_https)
            if seed in walked:
                continue
            walked.add(seed)
            bump("adapter.domains")  # domain attempted
            saved = resume_map.get(seed) if state is None else state
            yield from self._crawl_stream(
                seed,
                state=self._cursor_state(saved, seed=seed),
                budget=budget,
                stats=stats,
                progress_sink=bump,
                checkpoint=checkpoint,
            )

        # A source that yielded nothing while pages failed is not ok, even if
        # an earlier cycle of the same sweep yielded refs: the failures are
        # this cycle's evidence that the source is unhealthy now. A clean tail
        # with a prior yield stays a normal finish.
        if stats.refs_yielded == 0 and (
            stats.pages_failed or (not stats.had_prior_yield and stats.first_error)
        ):
            # Say what really happened. A run that read pages on one seed and
            # failed on another must not claim nothing was readable, and one
            # that read nothing must not pretend a document filter was the
            # problem. Page failures count even when some pages were read: a
            # source that yielded nothing is never a clean empty success.
            reason = stats.first_error or "page_failures"
            by_reason = ", ".join(
                f"{key}={count}" for key, count in sorted(stats.failure_reasons.items())
            )
            failed = (
                f"; {stats.pages_failed} page(s) failed ({by_reason})" if stats.pages_failed else ""
            )
            if stats.pages_read:
                detail = (
                    f"{stats.pages_read} institution page(s) were read but no matching "
                    f"documents; at least one seed was unreadable ({reason}){failed}"
                )
            else:
                detail = f"no institution page could be read{failed}"
            raise SourceUnavailable(reason, detail=detail)
        if stats.pages_failed:
            # Refs were produced, so this is not an abstention, but the losses
            # are not silent: the reasons are stable tokens, never URLs.
            logger.warning(
                "institution crawl: %d page(s) failed (%s) while %d ref(s) were yielded",
                stats.pages_failed,
                ", ".join(f"{key}={count}" for key, count in sorted(stats.failure_reasons.items())),
                stats.refs_yielded,
            )
