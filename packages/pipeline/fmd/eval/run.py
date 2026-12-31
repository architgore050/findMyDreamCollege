"""Offline evaluation runner (brief §19).

The runner replays the extraction *validation* path against committed fixtures:
recorded guided JSON -> family schema -> :func:`fmd.extract.validate.validate_document`
-> claims. No database, router, network or clock is involved. That means the
report is byte-for-byte reproducible for a fixed checkout.

It produces one JSON report with:

* golden-set verified/unverified counts (unverified rows never enter accuracy);
* extraction span P/R/F1, unit normalisation, abstention metrics;
* rejection correctness;
* provenance coverage (hard gate);
* interval coverage when interval predictions exist;
* per-entry canaries with a stable ``claims_hash``;
* drift vs ``--baseline`` when supplied.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from fmd.eval.drift import compare_reports
from fmd.eval.golden import REPO_ROOT, GoldenEntry, GoldenSet, GoldenValue, load_golden
from fmd.eval.metrics import (
    GoldenRow,
    Prediction,
    ProvenanceReport,
    PublishedNumber,
    claim_interval_bounds,
    interval_coverage,
    interval_observations_from_predictions,
    provenance_coverage,
    rejection_correctness,
    score_field,
    summarise_fields,
    unmatched_predictions,
)
from fmd.extract.schemas import schema_for
from fmd.extract.validate import Bands, validate_document
from fmd.paths import PathResolutionError, resolve_config_dir
from fmd.score.evidence import claims_hash

SCHEMA_VERSION = 1
DEFAULT_FAIL_UNDER = 1.0


class EvalError(RuntimeError):
    """The evaluation cannot run with the given inputs."""


@dataclass
class EvalOutcome:
    report: dict[str, Any]
    report_path: Path | None = None
    failures: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """Pass only when the computed report says pass AND no failures are set.

        Derived in this one place from both sources: an outcome built with
        failures omitted (the default) must never default to True against a
        report whose own ``ok`` is False or absent (legacy bypass).
        """
        if self.failures:
            return False
        return self.report.get("ok") is True


def _versions() -> dict[str, Any]:
    try:
        config_dir = resolve_config_dir()
        data = yaml.safe_load((config_dir / "weights.yaml").read_text(encoding="utf-8")) or {}
    except (PathResolutionError, OSError, yaml.YAMLError):
        return {"scorer_version": None, "weights_version": None}
    return {
        "scorer_version": data.get("scorer_version"),
        "weights_version": data.get("weights_version"),
    }


def _golden_row(name: str, row: GoldenValue) -> GoldenRow:
    identity = row.row
    return GoldenRow(
        field=name,
        value=row.value,
        unit=row.unit,
        quote=row.quote,
        status=row.status,
        expectation=row.expectation,
        printed_value=row.printed_value,
        printed_unit=row.printed_unit,
        reason=row.reason,
        context=row.context,
        disambiguation=row.disambiguation,
        row_label=identity.row_label if identity else None,
        column_header=identity.column_header if identity else None,
        value_cell=identity.value_cell if identity else None,
        table_page=identity.table_page if identity else None,
    )


def _prediction_from_claim(claim: Any) -> Prediction:
    qualifier = getattr(claim, "qualifier", None) or {}
    if not isinstance(qualifier, Mapping):
        qualifier = {}
    identity = qualifier.get("row")
    if not isinstance(identity, Mapping):
        identity = {}
    bounds = claim_interval_bounds(claim)
    return Prediction(
        field=claim.predicate,
        value=claim.value,
        unit=claim.unit,
        quote=claim.quote,
        char_start=claim.char_start,
        char_end=claim.char_end,
        method=claim.method,
        context=qualifier.get("context_quote"),
        disambiguation=qualifier.get("disambiguation"),
        row_label=identity.get("row_label"),
        column_header=identity.get("column_header"),
        value_cell=identity.get("value_cell"),
        table_page=identity.get("table_page"),
        interval_lo=None if bounds is None else bounds[0],
        interval_hi=None if bounds is None else bounds[1],
    )


def _entry_rows(entry: GoldenEntry) -> list[GoldenRow]:
    return [_golden_row(name, row) for name, row in entry.expected.items()]


def _load_recorded(entry: GoldenEntry, root: Path) -> tuple[str, dict[str, Any]]:
    if not entry.fixture or not entry.llm_fixture:
        raise EvalError(f"{entry.id}: extraction needs both fixture and llm_fixture")
    text_path = root / entry.fixture
    recorded_path = root / entry.llm_fixture
    if not text_path.is_file():
        raise EvalError(f"{entry.id}: text fixture not found: {entry.fixture}")
    if not recorded_path.is_file():
        raise EvalError(f"{entry.id}: recorded LLM fixture not found: {entry.llm_fixture}")
    payload = json.loads(recorded_path.read_text(encoding="utf-8"))
    content = payload.get("content") if isinstance(payload, Mapping) else None
    if not isinstance(content, Mapping):
        raise EvalError(f"{entry.id}: recorded fixture has no 'content' object")
    return text_path.read_text(encoding="utf-8"), dict(content)


def _evaluate_entry(
    entry: GoldenEntry, root: Path, *, bands: Bands, entity_id: int
) -> tuple[list[Any], str, dict[str, Any], list[Any]]:
    """Return ``(claims, text, per-entry extraction metrics, rejections)``."""

    if not entry.family:
        raise EvalError(f"{entry.id}: extraction entry has no family")
    text, content = _load_recorded(entry, root)
    model = schema_for(entry.family)
    try:
        document = model.model_validate(content)
    except Exception as exc:
        raise EvalError(f"{entry.id}: recorded content does not fit {entry.family}: {exc}") from exc
    validation = validate_document(
        document,
        text,
        extraction_id=0,
        entity_id=entity_id,
        bands=bands,
    )
    predictions = [_prediction_from_claim(claim) for claim in validation.claims]
    rows = _entry_rows(entry)
    unverified = sum(1 for row in rows if row.status != "verified")
    results = [
        score_field(row, next((p for p in predictions if p.field == row.field), None), text)
        for row in rows
        if row.status == "verified" and row.expectation in {"value", "abstain"}
    ]
    entry_metrics = summarise_fields(
        results,
        unverified_excluded=unverified,
        unmatched=unmatched_predictions(rows, predictions),
    ).as_dict()
    entry_metrics["claims"] = len(validation.claims)
    entry_metrics["rejections"] = len(validation.rejections)
    return validation.claims, text, entry_metrics, list(validation.rejections)


def _golden_traceability(golden: GoldenSet) -> dict[str, Any]:
    traces = golden.traces
    return {
        "verified_rows": golden.verified_rows,
        "unverified_rows": golden.unverified_rows,
        "fixture_verified": sum(1 for trace in traces if trace.traceability == "fixture"),
        "citation_only": sum(1 for trace in traces if trace.traceability == "citation"),
        "excluded": [trace.detail for trace in traces if trace.traceability == "unverified"],
    }


#: The published-claims join (BLOCKER fix-back): live, verification-supported
#: claims with their extraction text and snapshot chain. Column names are the
#: real schema (``claims.value_json``/``qualifier_json`` per migration 0001,
#: ``extractions.text``, ``snapshots.sha256``/``fetched_at``, ``documents.url``);
#: ``verification_status`` (migration 0005) and ``retired_at`` (migration 0035)
#: define the live+supported published set. The join lives here (eval), not in
#: repositories.py, by explicit patch-review instruction this round.
_PUBLISHED_CLAIMS_SQL = """
SELECT
    c.id AS claim_id,
    c.predicate,
    c.value_json,
    c.unit,
    c.qualifier_json,
    c.quote,
    c.char_start,
    c.char_end,
    c.method,
    e.text AS extraction_text,
    d.url AS url,
    s.fetched_at,
    s.sha256 AS snapshot_sha256
FROM claims c
JOIN extractions e ON e.id = c.extraction_id
JOIN snapshots s ON s.id = e.snapshot_id
JOIN documents d ON d.id = s.document_id
WHERE c.superseded_by IS NULL
  AND c.retired_at IS NULL
  AND c.verification_status = 'supported'
ORDER BY c.id
"""


def fetch_published_claim_rows(database: Any) -> list[dict[str, Any]]:
    """Fetch the published-claims join rows from ``database``.

    ``database`` is a :class:`fmd.db.connection.Database` (checkout via its
    ``connection()`` context) or a bare psycopg connection. Rows are dicts
    keyed by the join's real column/alias names (see ``_PUBLISHED_CLAIMS_SQL``).
    """

    from contextlib import nullcontext

    checkout = database.connection() if hasattr(database, "connection") else nullcontext(database)
    with checkout as conn:
        rows = conn.execute(_PUBLISHED_CLAIMS_SQL).fetchall()
    return [dict(row) for row in rows]


def _published_number_from_join_row(row: Mapping[str, Any]) -> PublishedNumber:
    """Map one real join row to a PublishedNumber (the deterministic span check).

    Real shapes only: ``value_json``/``qualifier_json`` (claims columns),
    ``extraction_text`` (extractions.text), ``url`` (documents.url),
    ``fetched_at``/``snapshot_sha256`` (snapshots). The claim-shaped dict fed
    to :meth:`PublishedNumber.from_claim` is built *from* these columns —
    no invented per-claim ``text``/``url``/``sha256`` fields are assumed.
    """
    qualifier = row.get("qualifier_json")
    claim = {
        "predicate": row.get("predicate") or "",
        "value": row.get("value_json"),
        "unit": row.get("unit"),
        "quote": row.get("quote"),
        "char_start": row.get("char_start"),
        "char_end": row.get("char_end"),
        "method": row.get("method") or "extracted",
        "qualifier": qualifier if isinstance(qualifier, Mapping) else {},
        "url": row.get("url"),
        "fetched_at": row.get("fetched_at"),
        "snapshot_sha256": row.get("snapshot_sha256"),
    }
    return PublishedNumber.from_claim(claim, text=row.get("extraction_text"))


def scan_published_provenance(rows: Any) -> ProvenanceReport:
    """Provenance scan over published claims (the real-corpus path).

    ``rows`` are join rows as returned by :func:`fetch_published_claim_rows`
    (real claims/extractions/snapshots/documents columns). Every measured
    claim must resolve its span against its extraction text *and* carry the
    full snapshot chain ``url + fetched_at + sha256`` (``require_snapshot``
    is always on here, ARCH-09). Zero measured claims is a failed gate (see
    :meth:`ProvenanceReport.gate_failed`), not a vacuous pass.
    """

    numbers = [_published_number_from_join_row(row) for row in rows]
    return provenance_coverage(numbers, require_snapshot=True)


def published_scan_failures(
    report: ProvenanceReport, fail_under: float = DEFAULT_FAIL_UNDER
) -> list[str]:
    """Gate failures for a published scan; empty means the scan passed.

    Fails on a vacuous/zero-claim report, on coverage below ``fail_under``,
    and on *any* unresolved (broken-span / missing-chain) claim regardless
    of threshold: a published broken span is never a pass.
    """

    failures: list[str] = []
    if report.vacuous:
        failures.append(
            "published provenance scan is vacuous: zero published claims "
            "(coverage is UNKNOWN, not 1.0)"
        )
    if report.unresolved:
        failures.append(
            f"published provenance scan found {len(report.unresolved)} unresolved "
            f"claim(s) (broken span or missing snapshot chain)"
        )
    if not report.vacuous and report.gate_failed(fail_under):
        failures.append(
            f"published provenance coverage {report.coverage} is below --fail-under {fail_under}"
        )
    return failures


def render_published_scan(report: ProvenanceReport) -> str:
    """One-screen count summary for ``fmd eval --published-scan``."""
    lines = [
        f"fmd eval --published-scan: provenance coverage: {report.coverage} "
        f"({report.resolved}/{report.total}, modelled excluded {report.modelled_excluded}, "
        f"non-numeric excluded {report.non_numeric_excluded})",
        f"  unresolved: {len(report.unresolved)}",
    ]
    for item in report.unresolved:
        lines.append(
            f"    - {item.get('predicate')}={item.get('value')!r}: {item.get('reason')}"
        )
    return "\n".join(lines)


def verification_gate_failures(verification: Mapping[str, Any]) -> list[str]:
    """Gate failures for a ``--verify-fixtures`` result (CR-08).

    The verification stream gates on its own result: zero evaluated claims
    is vacuous, a rejected correct claim or a false accept fails, every
    fabricated claim must be caught, nothing may be left unverified, and a
    budget/error stop fails. Empty means the verification run passed.
    """

    failures: list[str] = []
    total = int(verification.get("total") or 0)
    if total == 0:
        failures.append("verification fixtures are vacuous: zero claims evaluated")
    correct_rejected = int(verification.get("correct_rejected") or 0)
    if correct_rejected:
        failures.append(
            f"verification fixture rejected {correct_rejected} correct claim(s) (must be 0)"
        )
    false_accepts = int(verification.get("false_accepts") or 0)
    if false_accepts:
        failures.append(f"verification fixture false-accepted {false_accepts} fabrication(s)")
    fabricated_total = int(verification.get("fabricated_total") or 0)
    fabrication_caught = int(verification.get("fabrication_caught") or 0)
    if fabricated_total and fabrication_caught < fabricated_total:
        failures.append(
            f"verification fixture caught {fabrication_caught}/{fabricated_total} "
            "fabrications (all must be caught)"
        )
    unverified = int(verification.get("unverified") or 0)
    if unverified:
        failures.append(f"verification fixture left {unverified} claim(s) unverified")
    if verification.get("budget_exhausted"):
        failures.append("verification fixture exhausted its budget")
    error = verification.get("error")
    if error:
        failures.append(f"verification fixture error: {error}")
    return failures


def run_evaluation(
    golden_path: str | Path,
    *,
    root: str | Path | None = None,
    baseline_path: str | Path | None = None,
    require_snapshot: bool = False,
) -> EvalOutcome:
    base = Path(root) if root is not None else REPO_ROOT
    golden = load_golden(golden_path, root=base)
    bands = Bands.load()

    all_results: list[Any] = []
    unverified_excluded = 0
    all_rows: list[GoldenRow] = []
    canaries: dict[str, Any] = {}
    published: list[PublishedNumber] = []
    rejection_rows: list[GoldenRow] = []
    rejection_items: list[dict[str, Any]] = []
    all_unmatched: list[Any] = []
    all_interval_observations: list[tuple[float, float, float]] = []
    measured_entries = 0

    for index, entry in enumerate(golden.entries, start=1):
        rows = _entry_rows(entry)
        all_rows.extend(rows)
        rejection_rows.extend(rows)
        unverified_excluded += sum(1 for row in rows if row.status != "verified")
        if not entry.family:
            canaries[entry.id] = {
                "measured": False,
                "family": entry.family,
                "reason": "not an extraction fixture",
            }
            continue
        claims, text, entry_metrics, rejections = _evaluate_entry(
            entry, base, bands=bands, entity_id=index
        )
        measured_entries += 1
        prediction_list = [_prediction_from_claim(claim) for claim in claims]
        first_by_field: dict[str, Any] = {}
        for prediction in prediction_list:
            first_by_field.setdefault(prediction.field, prediction)
        entry_results = [
            score_field(row, first_by_field.get(row.field), text)
            for row in rows
            if row.status == "verified" and row.expectation in {"value", "abstain"}
        ]
        all_results.extend(entry_results)
        # CR-71: claims with no matching golden row (and duplicates beyond
        # the first per scored field) are false positives in precision.
        all_unmatched.extend(unmatched_predictions(rows, prediction_list))
        all_interval_observations.extend(
            interval_observations_from_predictions(rows, prediction_list)
        )
        rejection_items.extend(rejection.as_dict() for rejection in rejections)
        entry_metrics["claims_hash"] = claims_hash(claims)
        canaries[entry.id] = {
            "measured": True,
            "family": entry.family,
            "claims": len(claims),
            "claims_hash": entry_metrics.pop("claims_hash"),
            "extraction": entry_metrics,
        }
        published.extend(PublishedNumber.from_claim(claim, text=text) for claim in claims)

    extraction = summarise_fields(
        all_results, unverified_excluded=unverified_excluded, unmatched=all_unmatched
    )
    # Fixture replay carries no snapshot by construction, so it does not
    # require one by default; the published/real-corpus scan path
    # (scan_published_provenance) requires the full chain. Either way the
    # gate is non-vacuous: zero measured claims fails (ARCH-09).
    provenance = provenance_coverage(published, require_snapshot=require_snapshot)
    rejection = rejection_correctness(rejection_rows, rejection_items)
    # Computed from the claims' actual intervals (CR-71); when no replayed
    # claim carries one this is explicitly not_measured (coverage None),
    # never a silent pass and never a hardcoded empty result.
    intervals = interval_coverage(all_interval_observations)

    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "versions": _versions(),
        "golden": {
            "source": _display_path(Path(golden_path), base),
            **golden.as_dict(),
            "measured_entries": measured_entries,
            "unmeasured_verified_rows": _unmeasured_rows(golden, canaries),
        },
        "extraction": extraction.as_dict(),
        "rejection": rejection.as_dict(),
        "provenance": provenance.as_dict(),
        "interval_coverage": intervals.as_dict(),
        "golden_traceability": _golden_traceability(golden),
        "canaries": canaries,
        "drift": None,
        "gates": {
            "provenance_coverage": {
                "threshold": DEFAULT_FAIL_UNDER,
                "value": provenance.coverage,
                "passed": not provenance.gate_failed(DEFAULT_FAIL_UNDER),
            }
        },
        # Computed below by apply_gate (single source of gate truth);
        # placeholder so the key order/shape is stable if a reader races us.
        "ok": False,
    }

    failures = apply_gate(report, DEFAULT_FAIL_UNDER)
    report["ok"] = not failures

    if baseline_path is not None:
        baseline = _load_report(Path(baseline_path))
        report["drift"] = compare_reports(baseline, report)

    return EvalOutcome(report=report, failures=failures)


def _unmeasured_rows(golden: GoldenSet, canaries: Mapping[str, Any]) -> int:
    total = 0
    for entry in golden.entries:
        canary = canaries.get(entry.id) or {}
        if canary.get("measured"):
            continue
        total += len(entry.verified_rows)
    return total


def _display_path(path: Path, base: Path) -> str:
    try:
        return str(path.resolve().relative_to(base.resolve()))
    except ValueError:
        return str(path)


def _load_report(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EvalError(f"baseline report cannot be read: {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise EvalError(f"baseline report must be a JSON object: {path}")
    return payload


def apply_gate(report: Mapping[str, Any], fail_under: float = DEFAULT_FAIL_UNDER) -> list[str]:
    """Return gate failure messages; empty means the run may pass.

    Non-vacuous (ARCH-09): a report with zero measured published claims —
    coverage ``None``/UNKNOWN, ``vacuous=true``, or ``total=0`` even under a
    legacy vacuous 1.0 — fails the gate at any threshold.
    """

    provenance = report.get("provenance") or {}
    raw_coverage = provenance.get("coverage")
    coverage: float | None = (
        float(raw_coverage)
        if isinstance(raw_coverage, int | float) and not isinstance(raw_coverage, bool)
        else None
    )
    raw_total = provenance.get("total")
    total: int | None = (
        raw_total
        if isinstance(raw_total, int) and not isinstance(raw_total, bool)
        else None
    )
    # Missing/non-integer total is vacuous too: a legacy report carrying only
    # coverage==1.0 with no measured count measured nothing we can check.
    vacuous = bool(provenance.get("vacuous")) or total is None or total == 0 or coverage is None
    passed = not vacuous and coverage is not None and coverage >= fail_under
    gates = report.setdefault("gates", {})
    gates["provenance_coverage"] = {
        "threshold": fail_under,
        "value": coverage,
        "passed": passed,
    }
    failures: list[str] = []
    if vacuous:
        failures.append(
            "provenance gate is vacuous: zero measured published claims "
            "(coverage is UNKNOWN, not 1.0)"
        )
    elif coverage is not None and coverage < fail_under:
        failures.append(
            f"provenance coverage {coverage:.4f} is below --fail-under {fail_under:.4f}"
        )
    return failures


def write_report(report: Mapping[str, Any], path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(report, indent=2, sort_keys=True, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    return target


def render_summary(report: Mapping[str, Any], *, report_path: Path | None = None) -> str:
    extraction = report.get("extraction") or {}
    provenance = report.get("provenance") or {}
    golden = report.get("golden") or {}
    lines = [
        "fmd eval: golden entries {entries} "
        "(verified rows {verified}, unverified {unverified})".format(
            entries=golden.get("entries", 0),
            verified=golden.get("verified_rows", 0),
            unverified=golden.get("unverified_rows", 0),
        ),
        "  extraction: evaluated {evaluated} precision {precision} recall {recall} f1 {f1} "
        "value_acc {value_accuracy} unit_acc {unit} abstention {abstention}".format(
            evaluated=extraction.get("evaluated", 0),
            precision=extraction.get("precision"),
            recall=extraction.get("recall"),
            f1=extraction.get("f1"),
            value_accuracy=extraction.get("value_accuracy"),
            unit=extraction.get("unit_normalisation_accuracy"),
            abstention=extraction.get("abstention_correctness"),
        ),
        "  row attribution: checks {checks} correct {correct} accuracy {accuracy} "
        "wrong {wrong} (row-context rows {rows})".format(
            checks=extraction.get("row_attribution_checks", 0),
            correct=extraction.get("row_attribution_correct", 0),
            accuracy=extraction.get("row_attribution_accuracy"),
            wrong=extraction.get("wrong_attributions", 0),
            rows=extraction.get("row_context_rows", 0),
        ),
        "  provenance coverage: {coverage} "
        "({resolved}/{total}, modelled excluded {modelled})".format(
            coverage=provenance.get("coverage"),
            resolved=provenance.get("resolved", 0),
            total=provenance.get("total", 0),
            modelled=provenance.get("modelled_excluded", 0),
        ),
        "  interval coverage: n={n} coverage={coverage} status={status}".format(
            n=(report.get("interval_coverage") or {}).get("n", 0),
            coverage=(report.get("interval_coverage") or {}).get("coverage"),
            status=(report.get("interval_coverage") or {}).get("status", "not_measured"),
        ),
    ]
    gate = (report.get("gates") or {}).get("provenance_coverage") or {}
    lines.append(
        "  gate provenance>={threshold}: {status}".format(
            threshold=gate.get("threshold"),
            status="PASS" if gate.get("passed") else "FAIL",
        )
    )
    drift = report.get("drift")
    if isinstance(drift, Mapping):
        lines.append(
            "  drift: unexplained={unexplained} ranking_churn={churn}".format(
                unexplained=drift.get("unexplained"),
                churn=(drift.get("ranking") or {}).get("churn"),
            )
        )
    if report_path is not None:
        lines.append(f"  report: {report_path}")
    return "\n".join(lines)


__all__ = [
    "DEFAULT_FAIL_UNDER",
    "EvalError",
    "EvalOutcome",
    "apply_gate",
    "fetch_published_claim_rows",
    "published_scan_failures",
    "render_published_scan",
    "render_summary",
    "run_evaluation",
    "scan_published_provenance",
    "verification_gate_failures",
    "write_report",
]
