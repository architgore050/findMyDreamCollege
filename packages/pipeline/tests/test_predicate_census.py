"""Producer census contract (ARCH-04 / CR-04, CR-44).

Every registry predicate is classified exactly once: it has an extraction
``FieldSpec`` producer, a materialiser/derived producer, or it is declared
unimplemented here with a reason. Every predicate consumed by the hard
filters, the gaming flags or the sub-scores must be classified — a new
consumer predicate appearing in an enumerated scanned position (see
:func:`scan_source`) without declaration fails this test, as does a stale
declaration whose producer has landed.

Two directions, both enforced:

* declared tuples -> census: ``FILTER_PREDICATES`` /
  ``FLAGS_CONSUMED_PREDICATES`` (plus registry component predicates) must be
  classified and registry-known;
* source -> declared tuples: an AST scan of ``fmd/filters/impl.py`` and
  ``fmd/score/flags.py`` collects predicate literals/constants in the
  enumerated positions documented on :func:`scan_source` (consumer-helper
  arguments, ``canonical``/``predicate`` keywords, and comparisons against
  predicate-bearing operands); every scanned literal must be in the declared
  tuple for its file and must classify. An undeclared literal introduced in
  one of those enumerated positions therefore fails here even if nobody adds
  it to the declared tuple. This is not universal coverage: dynamically
  constructed predicates and opaque helper/variable names can evade an AST
  scan (see the ``scan_source`` docstring for the exact covered/not-covered
  list), so prose must never claim "any" new consumer predicate is caught.

Counts frozen from the counter-B census at ca454f0: 104 registry predicates,
61 with a FieldSpec producer, 43 without (8 of those have a derived producer,
35 are declared unimplemented). No extract producer is added by this wave.
"""

from __future__ import annotations

import ast
from datetime import UTC, datetime
from pathlib import Path

import fmd.filters.impl
import fmd.score.flags
from fmd.extract.schemas import predicate_specs
from fmd.filters.impl import FILTER_PREDICATES
from fmd.score.flags import FLAGS_CONSUMED_PREDICATES
from fmd.score.predicates import PredicateRegistry

OBSERVED = datetime(2026, 11, 16, 9, 30, tzinfo=UTC)

#: Predicates with a derived (non-FieldSpec) producer: a programme-row
#: classification/bridge or a value computed by the cost model. A derived
#: *value* is not a derived *claim* where the justification says so.
DERIVED_PRODUCERS: dict[str, str] = {
    "credential_level": (
        "programme-row classification: ingest/programmes.py credential_level_for "
        "derives it from the programme-name claim (no credential_level claim)"
    ),
    "medium_of_instruction": (
        "programme-row bridge: ingest/programmes.py carries curriculum.medium "
        "(a FieldSpec producer) onto programmes.medium (no claim of this name)"
    ),
    "tcoa": (
        "derived value: fmd.cost.compute CostSnapshot.tcoa money band; "
        "no tcoa claim is written (ARCH-06 residual)"
    ),
    "tcoa_lo": (
        "derived value: fmd.cost.compute CostSnapshot.tcoa.lo; no tcoa_lo claim "
        "is written, so the budget filter's claim path is still producerless"
    ),
    "tcoa_hi": (
        "derived value: fmd.cost.compute CostSnapshot.tcoa.hi; "
        "no tcoa_hi claim is written (ARCH-06 residual)"
    ),
    "net_price": (
        "derived value: fmd.cost.compute CostSnapshot.net_price; "
        "no net_price claim is written (ARCH-06 residual)"
    ),
    "dsr25": (
        "derived value: fmd.cost.compute CostSnapshot.dsr25, consumed "
        "snapshot-first by affordability_roi; no dsr25 claim is written"
    ),
    "affordability_gap": (
        "derived value: fmd.cost.compute CostSnapshot.affordability_gap, "
        "consumed snapshot-first by affordability_roi; no claim is written"
    ),
}

#: Registry predicates with no producer of any kind. Each entry names the
#: consumer that therefore cannot fire on real extracted claims yet.
DECLARED_UNIMPLEMENTED: dict[str, str] = {
    "applicants_per_seat": "sub-score component (admission_realism decay); no producer",
    "autonomous": "registry row with no FieldSpec, materialiser or consumer producer",
    "autonomous_status": "sub-score component (academic_quality); no producer",
    "city_safety_index": "sub-score component (student_life_safety); no producer",
    "collateral_free_available": "sub-score component (financing_feasibility); no producer",
    "cutoff_pct": "sub-score component (admission_realism margin); no producer",
    "departments_rotated": "sub-score component (clinical_training); no producer",
    "eligibility_max_age": "filter input (eligibility); no producer",
    "eligibility_min_aggregate_pct": "filter input + sub-score component; no producer",
    "eligibility_min_pcb_pct": "filter input (eligibility); no producer",
    "eligibility_requires_subjects": "filter input (eligibility); no producer",
    "exam_registration_closes": (
        "legacy filter-input row superseded in filters by exam.registration_closes "
        "(FieldSpec); no producer writes this predicate"
    ),
    "exam_registration_opens": (
        "legacy filter-input row superseded in filters by exam.registration_opens "
        "(FieldSpec); no producer writes this predicate"
    ),
    "exam_required": (
        "legacy filter-input row superseded in filters by exam.name (FieldSpec); "
        "api.py still reads it (outside this wave's files)"
    ),
    "exam_requires_travel": (
        "legacy filter-input row superseded in filters by exam.requires_travel "
        "(FieldSpec); no producer writes this predicate"
    ),
    "faculty_count": "sub-score component (academic_quality); no producer",
    "gender_safety_measures": "sub-score component (student_life_safety); no producer",
    "hostel_available": "sub-score component (student_life_safety); no producer",
    "intake_cycles": "filter input (intake_year_available, count semantics); no producer",
    "internship_to_offer_conversion_12m": "sub-score component + flag input; no producer",
    "lab_equipment_verified": "sub-score component (clinical_training); no producer",
    "language_min_score": "filter input (language); no producer",
    "language_test_required": "filter input (language); no producer",
    "loan_terms_published": "sub-score component (financing_feasibility); no producer",
    "nabh_hospital": "sub-score component (clinical_training); no producer",
    "nabl_accredited_lab": "sub-score component (clinical_training); no producer",
    "nirf_rank_institution": "sub-score component (academic_quality); no producer",
    "p25_first_year_salary": "flag + cost input; no producer (quantiles unwired)",
    "p25_salary_to_col_ratio": "sub-score component (outcomes saturating); no producer",
    "registration_conversion_12m": "sub-score component + flag input; no producer",
    "review_aspect_safety": "sub-score component (student_life_safety); no producer",
    "salary_growth_3y": "sub-score component + flag input; no producer",
    "student_work_legal_hours": "sub-score component (financing_feasibility); no producer",
    "subsidy_eligible": "sub-score component (financing_feasibility); no producer",
    "support_services_count": "sub-score component (student_life_safety); no producer",
}


def _registry(registry) -> PredicateRegistry:
    return PredicateRegistry.from_config(registry.predicates)


def test_registry_census_partitions_every_predicate(registry) -> None:
    pred_registry = _registry(registry)
    produced = set(predicate_specs())
    derived = set(DERIVED_PRODUCERS)
    declared = set(DECLARED_UNIMPLEMENTED)

    # Frozen counter-B counts at ca454f0: 104 = 61 produced + 8 derived + 35 declared.
    assert len(pred_registry.all_predicates()) == 104
    assert len(produced) == 61
    assert len(derived) == 8
    assert len(declared) == 35

    assert produced.isdisjoint(derived)
    assert produced.isdisjoint(declared)
    assert derived.isdisjoint(declared)
    assert produced | derived | declared == set(pred_registry.all_predicates())
    assert all(reason.strip() for reason in DECLARED_UNIMPLEMENTED.values())
    assert all(reason.strip() for reason in DERIVED_PRODUCERS.values())


def test_every_consumed_predicate_is_classified(registry) -> None:
    pred_registry = _registry(registry)
    produced = set(predicate_specs())
    classified = produced | set(DERIVED_PRODUCERS) | set(DECLARED_UNIMPLEMENTED)

    sub_score_consumed = {
        predicate
        for predicates in pred_registry.component_predicates().values()
        for predicate in predicates
    }
    consumed = set(FILTER_PREDICATES) | set(FLAGS_CONSUMED_PREDICATES) | sub_score_consumed

    undeclared = consumed - classified
    assert not undeclared, (
        "consumer predicates with no producer and no census declaration: "
        f"{sorted(undeclared)} — add a FieldSpec/materialiser producer or "
        "declare the predicate unimplemented above with a reason"
    )
    # Every consumed name must at least be a registry predicate (or an alias
    # of one): consumers never invent vocabulary outside the registry.
    for predicate in consumed:
        assert pred_registry.canonical_for(predicate) is not None, predicate

    # The eligibility filter requires the whole registry eligibility_* family
    # (CR-26): a new family member must join FILTER_PREDICATES explicitly.
    family = {
        predicate
        for predicate in pred_registry.all_predicates()
        if predicate.startswith("eligibility_")
    }
    assert family <= set(FILTER_PREDICATES)


# ---------------------------------------------------------------------------
# Source -> declared-tuples direction: AST scan of the consumer modules.
# ---------------------------------------------------------------------------

#: Consumer helpers and the 0-based positional index of the predicate
#: argument fed to them. ``all``/``latest``/``resolve`` are ClaimIndex /
#: PredicateRegistry methods.
_CONSUMER_HELPER_ARGS: dict[str, tuple[int, ...]] = {
    "_latest_for": (2,),  # (index, registry, canonical, ...)
    "_claims_for": (2,),  # (index, registry, canonical)
    "_names_for": (1,),  # (registry, canonical)
    "all": (0,),
    "latest": (0,),
    "resolve": (0,),
}

#: Suffix forms of the ``*_for`` helpers above: a call whose function name
#: ends with one of these keys uses the same predicate-arg index. Exact
#: ``all``/``latest``/``resolve`` names are *not* suffix-matched (so e.g.
#: ``install`` is not a consumer helper).
_CONSUMER_HELPER_SUFFIXES: dict[str, tuple[int, ...]] = {
    "_latest_for": (2,),
    "_claims_for": (2,),
    "_names_for": (1,),
}

#: Keyword names that themselves signal a predicate argument, on any call.
_PREDICATE_KEYWORDS = frozenset({"canonical", "predicate", "canonical_predicate"})

#: Variable names that are predicate-bearing by convention.
_PREDICATE_NAMES = frozenset({"canonical", "predicate", "canonical_predicate"})

#: Attribute names that are predicate-bearing (``claim.predicate``, ...).
_PREDICATE_ATTRS = frozenset({"predicate", "canonical", "canonical_predicate"})

#: Call names that return a canonical predicate (``_canonical(claim)``, ...).
_CANONICAL_CALLS = frozenset(
    {"_canonical", "canonical", "canonical_for", "canonicalize", "canonical_predicate"}
)

#: Calls whose first argument's literal strings pass through unchanged.
_LITERAL_WRAPPER_CALLS = frozenset({"tuple", "list", "set", "frozenset", "sorted", "str"})

_COMPARE_OPS = (ast.Eq, ast.NotEq, ast.In, ast.NotIn)
_MAX_FOLDED = 64


def _call_name(node: ast.Call) -> str | None:
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _has_predicate_token(name: str) -> bool:
    """True when a ``predicate``/``canonical`` token appears in ``name``.

    Token-based (split on ``_``) so ``predicates`` (a registry object) and
    ``_predicates_for`` do not qualify, while ``canonical_name``,
    ``get_predicate`` and ``_canonical`` do.
    """

    return any(token in {"predicate", "canonical"} for token in name.lower().split("_"))


class _Scope:
    __slots__ = ("kind", "pred", "values")

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self.values: dict[str, tuple[str, ...]] = {}
        self.pred: dict[str, bool] = {}


class _SourceScanner:
    """Sequential, per-scope AST walker collecting scanned predicate literals."""

    def __init__(self) -> None:
        self.found: set[str] = set()
        self.scopes: list[_Scope] = []

    def _lookup(self, name: str) -> tuple[str, ...]:
        for scope in reversed(self.scopes):
            if name in scope.values:
                return scope.values[name]
        return ()

    def _is_predicate_name(self, name: str) -> bool:
        if name in _PREDICATE_NAMES or _has_predicate_token(name):
            return True
        for scope in reversed(self.scopes):
            if name in scope.pred:
                return scope.pred[name]
        return False

    def _is_predicate_bearing(self, node: ast.AST) -> bool:
        if isinstance(node, ast.Name):
            return self._is_predicate_name(node.id)
        if isinstance(node, ast.Attribute):
            return node.attr in _PREDICATE_ATTRS or _has_predicate_token(node.attr)
        if isinstance(node, ast.Call):
            name = _call_name(node)
            if (
                name in _CANONICAL_CALLS
                or (name is not None and name.endswith("canonical"))
                or (name is not None and _has_predicate_token(name))
            ):
                return True
            if name == "str" and any(self._is_predicate_bearing(arg) for arg in node.args):
                return True
            # A method/attribute chain on a predicate-bearing value, e.g.
            # ``canonical.strip()``.
            return isinstance(node.func, ast.Attribute) and self._is_predicate_bearing(
                node.func.value
            )
        if isinstance(node, ast.Subscript):
            if self._is_predicate_bearing(node.value):
                return True
            # Dict-style field access, e.g. ``claim["predicate"]``.
            return any(_has_predicate_token(key) for key in self._literal_strings(node.slice))
        if isinstance(node, ast.BinOp):
            return self._is_predicate_bearing(node.left) or self._is_predicate_bearing(node.right)
        if isinstance(node, ast.BoolOp):
            return any(self._is_predicate_bearing(value) for value in node.values)
        if isinstance(node, ast.IfExp):
            return self._is_predicate_bearing(node.body) or self._is_predicate_bearing(node.orelse)
        if isinstance(node, ast.JoinedStr):
            return any(self._is_predicate_bearing(value) for value in node.values)
        if isinstance(node, ast.FormattedValue):
            return self._is_predicate_bearing(node.value)
        if isinstance(node, ast.Starred):
            return self._is_predicate_bearing(node.value)
        if isinstance(node, ast.NamedExpr):
            return self._is_predicate_bearing(node.value)
        return False

    def _literal_strings(self, node: ast.AST) -> tuple[str, ...]:
        """String literals ``node`` folds to, or ``()`` when it cannot be folded.

        Folding covers: string constants; ``Name`` resolved per-scope to
        folded literals; tuple/list/set (and ``*``) elements; ``+`` of two
        folded strings; f-strings where every interpolated part folds;
        ``or``/conditional branches; literal-wrapper calls
        (``tuple``/``list``/``set``/``frozenset``/``sorted``/``str``);
        ``sep.join((...))`` over a literal tuple/list/set; subscript/slice
        of a folded string; and, in predicate position, a folded subscript
        key (``MAP["salary.median"]``).
        """
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return (node.value,)
        if isinstance(node, ast.Name):
            return self._lookup(node.id)
        if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
            values: list[str] = []
            for elt in node.elts:
                values.extend(self._literal_strings(elt))
            return tuple(values)
        if isinstance(node, ast.Starred):
            return self._literal_strings(node.value)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            left = self._literal_strings(node.left)
            right = self._literal_strings(node.right)
            if not left or not right:
                return ()
            return tuple(a + b for a in left for b in right)[:_MAX_FOLDED]
        if isinstance(node, ast.BoolOp):
            values = []
            for value in node.values:
                values.extend(self._literal_strings(value))
            return tuple(dict.fromkeys(values))
        if isinstance(node, ast.IfExp):
            folded = (*self._literal_strings(node.body), *self._literal_strings(node.orelse))
            return tuple(dict.fromkeys(folded))
        if isinstance(node, ast.JoinedStr):
            parts: list[tuple[str, ...]] = []
            for value in node.values:
                folded_part = self._literal_strings(value)
                if not folded_part:
                    return ()
                parts.append(folded_part)
            combos = [""]
            for part in parts:
                combos = [a + b for a in combos for b in part][:_MAX_FOLDED]
            return tuple(combos)
        if isinstance(node, ast.FormattedValue):
            return self._literal_strings(node.value)
        if isinstance(node, ast.NamedExpr):
            return self._literal_strings(node.value)
        if isinstance(node, ast.Subscript):
            return self._subscript_strings(node)
        if isinstance(node, ast.Call):
            return self._call_strings(node)
        return ()

    def _subscript_strings(self, node: ast.Subscript) -> tuple[str, ...]:
        base = self._literal_strings(node.value)
        slice_node = node.slice
        if base:
            folded = self._slice_folded_string(base, slice_node)
            if folded:
                return folded
        # Dict-style key in predicate position, e.g. ``MAP["salary.median"]``.
        return self._literal_strings(slice_node)

    def _slice_folded_string(self, base: tuple[str, ...], slice_node: ast.expr) -> tuple[str, ...]:
        if (
            isinstance(slice_node, ast.Constant)
            and isinstance(slice_node.value, int)
            and not isinstance(slice_node.value, bool)
        ):
            out = []
            for text in base:
                try:
                    out.append(text[slice_node.value])
                except IndexError:
                    continue
            return tuple(out)
        if isinstance(slice_node, ast.Slice):
            bounds = [
                self._int_bound(part)
                for part in (slice_node.lower, slice_node.upper, slice_node.step)
            ]
            if all(bound != "?" for bound in bounds):
                out = []
                for text in base:
                    try:
                        out.append(text[slice(bounds[0], bounds[1], bounds[2])])  # type: ignore[arg-type]
                    except (ValueError, IndexError):
                        continue
                return tuple(out)
        return ()

    @staticmethod
    def _int_bound(node: ast.expr | None) -> int | None | str:
        if node is None:
            return None
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return node.value
        if (
            isinstance(node, ast.UnaryOp)
            and isinstance(node.op, ast.USub)
            and isinstance(node.operand, ast.Constant)
            and isinstance(node.operand.value, int)
        ):
            return -node.operand.value
        return "?"

    def _call_strings(self, node: ast.Call) -> tuple[str, ...]:
        name = _call_name(node)
        if name in _LITERAL_WRAPPER_CALLS and node.args:
            return self._literal_strings(node.args[0])
        if (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "join"
            and node.args
            and isinstance(node.args[0], (ast.Tuple, ast.List, ast.Set))
        ):
            separators = self._literal_strings(node.func.value)
            if len(separators) != 1:
                return ()
            combos: list[tuple[str, ...]] = [()]
            for elt in node.args[0].elts:
                folded_elt = self._literal_strings(elt)
                if not folded_elt:
                    return ()
                combos = [combo + (v,) for combo in combos for v in folded_elt][:_MAX_FOLDED]
            return tuple(separators[0].join(combo) for combo in combos)
        return ()

    def _assign_name(self, name: str, values: tuple[str, ...], predicate_bearing: bool) -> None:
        if not self.scopes:
            self.scopes.append(_Scope("module"))
        scope = self.scopes[-1]
        scope.values[name] = tuple(values)
        scope.pred[name] = bool(predicate_bearing or name in _PREDICATE_NAMES)
        if "PREDICATE" in name:
            self.found.update(values)

    def _assign_target(
        self,
        target: ast.expr,
        value_node: ast.expr | None = None,
        *,
        values: tuple[str, ...] | None = None,
        predicate_bearing: bool | None = None,
    ) -> None:
        if values is None:
            values = self._literal_strings(value_node) if value_node is not None else ()
        if predicate_bearing is None:
            predicate_bearing = (
                self._is_predicate_bearing(value_node) if value_node is not None else False
            )
        if isinstance(target, ast.Name):
            self._assign_name(target.id, values, predicate_bearing)
        elif isinstance(target, ast.Starred):
            self._assign_target(
                target.value, value_node, values=values, predicate_bearing=predicate_bearing
            )
        elif isinstance(target, (ast.Tuple, ast.List)):
            if isinstance(value_node, (ast.Tuple, ast.List)) and len(value_node.elts) == len(
                target.elts
            ):
                for sub_target, sub_value in zip(target.elts, value_node.elts, strict=True):
                    self._assign_target(sub_target, sub_value)
            else:
                for sub_target in target.elts:
                    self._assign_target(
                        sub_target, value_node, values=values, predicate_bearing=predicate_bearing
                    )
        else:
            self.visit(target)

    def _assign_loop_target(self, target: ast.expr, iter_node: ast.expr) -> None:
        predicate_bearing = self._is_predicate_bearing(iter_node) or (
            isinstance(iter_node, ast.Name) and "PREDICATE" in iter_node.id
        )
        if isinstance(target, ast.Name):
            self._assign_name(target.id, self._literal_strings(iter_node), predicate_bearing)
        elif isinstance(target, ast.Starred):
            self._assign_loop_target(target.value, iter_node)
        elif isinstance(target, (ast.Tuple, ast.List)):
            if isinstance(iter_node, (ast.Tuple, ast.List, ast.Set)):
                per_position: list[list[str]] = [[] for _ in target.elts]
                distributed = False
                for elt in iter_node.elts:
                    if isinstance(elt, (ast.Tuple, ast.List)) and len(elt.elts) == len(target.elts):
                        distributed = True
                        for position, sub in enumerate(elt.elts):
                            per_position[position].extend(self._literal_strings(sub))
                if distributed:
                    for sub_target, position_values in zip(target.elts, per_position, strict=True):
                        self._assign_target(
                            sub_target,
                            values=tuple(position_values),
                            predicate_bearing=predicate_bearing,
                        )
                    return
            for sub_target in target.elts:
                self._assign_target(
                    sub_target,
                    iter_node,
                    values=self._literal_strings(iter_node),
                    predicate_bearing=predicate_bearing,
                )
        else:
            self.visit(target)

    def _visit_argument_defaults(self, args: ast.arguments) -> None:
        for default in args.defaults:
            self.visit(default)
        for default in args.kw_defaults:
            if default is not None:
                self.visit(default)

    def _visit_function_body(
        self, args: ast.arguments, body: list[ast.stmt], annotations: list[ast.expr | None]
    ) -> None:
        outer_scopes = self.scopes
        # Class scopes are not visible as bare names inside methods.
        self.scopes = [scope for scope in outer_scopes if scope.kind != "class"]
        self.scopes.append(_Scope("function"))
        try:
            all_args = [
                *getattr(args, "posonlyargs", []),
                *args.args,
                *args.kwonlyargs,
            ]
            if args.vararg is not None:
                all_args.append(args.vararg)
            if args.kwarg is not None:
                all_args.append(args.kwarg)
            for arg in all_args:
                self._assign_name(arg.arg, (), arg.arg in _PREDICATE_NAMES)
            for annotation in annotations:
                if annotation is not None:
                    self.visit(annotation)
            for statement in body:
                self.visit(statement)
        finally:
            self.scopes = outer_scopes

    def visit(self, node: ast.AST | None) -> None:
        if node is None:
            return
        if isinstance(node, ast.Module):
            self.scopes.append(_Scope("module"))
            try:
                for statement in node.body:
                    self.visit(statement)
            finally:
                self.scopes.pop()
            return
        if isinstance(node, ast.ClassDef):
            for decorator in node.decorator_list:
                self.visit(decorator)
            for base in node.bases:
                self.visit(base)
            for keyword in node.keywords:
                self.visit(keyword.value)
            self.scopes.append(_Scope("class"))
            try:
                for statement in node.body:
                    self.visit(statement)
            finally:
                self.scopes.pop()
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for decorator in node.decorator_list:
                self.visit(decorator)
            self._visit_argument_defaults(node.args)
            annotations = [
                *(arg.annotation for arg in getattr(node.args, "posonlyargs", [])),
                *(arg.annotation for arg in node.args.args),
                *(arg.annotation for arg in node.args.kwonlyargs),
                node.args.vararg.annotation if node.args.vararg else None,
                node.args.kwarg.annotation if node.args.kwarg else None,
                node.returns,
            ]
            self._visit_function_body(node.args, node.body, annotations)
            return
        if isinstance(node, ast.Lambda):
            self._visit_argument_defaults(node.args)
            outer_scopes = self.scopes
            self.scopes = [scope for scope in outer_scopes if scope.kind != "class"]
            self.scopes.append(_Scope("function"))
            try:
                self.visit(node.body)
            finally:
                self.scopes = outer_scopes
            return
        if isinstance(node, ast.Assign):
            self.visit(node.value)
            for target in node.targets:
                self._assign_target(target, node.value)
            return
        if isinstance(node, ast.AnnAssign):
            if node.value is not None:
                self.visit(node.value)
                self._assign_target(node.target, node.value)
            elif not isinstance(node.target, ast.Name):
                self.visit(node.target)
            return
        if isinstance(node, ast.AugAssign):
            self.visit(node.value)
            if isinstance(node.target, ast.Name):
                predicate_bearing = self._is_predicate_name(node.target.id)
                combined: tuple[str, ...] = ()
                if isinstance(node.op, ast.Add):
                    old = self._lookup(node.target.id)
                    new_values = self._literal_strings(node.value)
                    if old and new_values:
                        combined = tuple(a + b for a in old for b in new_values)[:_MAX_FOLDED]
                self._assign_name(node.target.id, combined, predicate_bearing)
            else:
                self.visit(node.target)
            return
        if isinstance(node, ast.NamedExpr):
            self.visit(node.value)
            self._assign_target(node.target, node.value)
            return
        if isinstance(node, (ast.For, ast.AsyncFor)):
            self.visit(node.iter)
            self._assign_loop_target(node.target, node.iter)
            for statement in node.body:
                self.visit(statement)
            for statement in node.orelse:
                self.visit(statement)
            return
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            self.scopes.append(_Scope("comprehension"))
            try:
                for generator in node.generators:
                    self.visit(generator.iter)
                    self._assign_loop_target(generator.target, generator.iter)
                    for condition in generator.ifs:
                        self.visit(condition)
                if isinstance(node, ast.DictComp):
                    self.visit(node.key)
                    self.visit(node.value)
                else:
                    self.visit(node.elt)
            finally:
                self.scopes.pop()
            return
        if isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                self.visit(item.context_expr)
                if item.optional_vars is not None:
                    self._assign_target(item.optional_vars, values=(), predicate_bearing=False)
            for statement in node.body:
                self.visit(statement)
            return
        if isinstance(node, ast.ExceptHandler):
            if node.type is not None:
                self.visit(node.type)
            if node.name:
                self._assign_name(node.name, (), False)
            for statement in node.body:
                self.visit(statement)
            return
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                bound = alias.asname or alias.name.split(".")[0]
                self._assign_name(bound, (), False)
            return
        if isinstance(node, ast.Call):
            self._visit_call(node)
            return
        if isinstance(node, ast.Compare):
            self._visit_compare(node)
            return
        for child in ast.iter_child_nodes(node):
            self.visit(child)

    def _visit_call(self, node: ast.Call) -> None:
        # Children first so nested calls and walrus bindings are seen before
        # the outer call is resolved.
        self.visit(node.func)
        for arg in node.args:
            self.visit(arg)
        for keyword in node.keywords:
            self.visit(keyword.value)
        name = _call_name(node)
        positions: tuple[int, ...] = ()
        if name is not None:
            if name in _CONSUMER_HELPER_ARGS:
                positions = _CONSUMER_HELPER_ARGS[name]
            else:
                for suffix, suffix_positions in _CONSUMER_HELPER_SUFFIXES.items():
                    if name.endswith(suffix):
                        positions = suffix_positions
                        break
        for position in positions:
            if position < len(node.args):
                self.found.update(self._literal_strings(node.args[position]))
        for keyword in node.keywords:
            if keyword.arg in _PREDICATE_KEYWORDS:
                self.found.update(self._literal_strings(keyword.value))

    def _visit_compare(self, node: ast.Compare) -> None:
        self.visit(node.left)
        for comparator in node.comparators:
            self.visit(comparator)
        operands = [node.left, *node.comparators]
        for index, op in enumerate(node.ops):
            if not isinstance(op, _COMPARE_OPS):
                continue
            left, right = operands[index], operands[index + 1]
            if self._is_predicate_bearing(left):
                self.found.update(self._literal_strings(right))
            if self._is_predicate_bearing(right):
                self.found.update(self._literal_strings(left))


def scan_source(text: str) -> set[str]:
    """Collect predicate literals in the enumerated positions in ``text``.

    Covered patterns (exactly these; anything else is not claimed):

    * Assignments at module, class, local, comprehension and loop scope --
      ``Assign`` and ``AnnAssign`` (``X: str = "..."``), ``+=`` string
      concatenation, walrus bindings, ``for``/comprehension targets and
      tuple-unpacking targets -- binding folded string literals to a
      ``Name``. Resolution is per-scope and sequential (a later binding in
      a nearer scope shadows an earlier one). Names containing
      ``PREDICATE`` contribute their folded literals even when unused.
    * Calls to consumer helpers in :data:`_CONSUMER_HELPER_ARGS` by exact
      function name, or by the ``_latest_for``/``_claims_for``/``_names_for``
      suffixes in :data:`_CONSUMER_HELPER_SUFFIXES`: the predicate argument
      at the recorded index, resolved through the rules above. Any call
      with a ``canonical``/``predicate``/``canonical_predicate`` keyword
      argument also contributes that argument's folded literals.
    * ``==``/``!=``/``in``/``not in`` comparisons where one operand is
      predicate-bearing: a name containing a ``predicate``/``canonical``
      token (``canonical``, ``predicate``, ``canonical_name``; parameters
      included), a variable assigned in-scope from a predicate-bearing
      expression (directly, via a loop over a ``PREDICATE``-named iterable,
      or via another such variable), an attribute with such a token
      (``claim.predicate``, ``obj.canonical_name``), a subscript keyed by
      such a token (``claim["predicate"]``), or a call whose name has such
      a token (``_canonical``/``canonical_for``/``get_predicate``), a
      ``str(...)`` of a predicate-bearing value, or a method on a
      predicate-bearing value. The other operand contributes its folded
      literals, including tuple/list/set literals and names resolving to
      them (``canonical in ("...",)``, ``canonical in SOME_TUPLE``).
    * Constant folding of the other side / helper argument: string
      concatenation (``+``), f-strings and ``+=`` where every part folds,
      ``sep.join((...))`` over a literal sequence, subscript/slice of a
      folded string, a folded subscript key in predicate position, and
      ``tuple``/``list``/``set``/``frozenset``/``sorted``/``str`` wrappers.

    NOT scanned (an AST scan cannot prove these, and this scanner does not
    claim to):

    * Dynamically built strings: any part coming from an opaque call,
      parameter, attribute or unresolved name -- e.g. ``f"salary.{sfx}"``,
      ``"salary." + suffix``, ``join`` over a non-literal, ``getattr``.
    * Arbitrary new helper names that are neither exact nor suffix matches
      above and carry no ``canonical``/``predicate`` keyword; values
      returned by opaque calls (registry-derived names not written as
      literals/constants in the scanned file); predicates stored on
      attributes (``self.X = "..."``) or in dicts and later read back.
    * Comparisons against non-predicate-bearing operands however shaped
      (``outcome == "..."``, ``_norm(x) == "..."``, ``x == "..."`` for an
      opaque ``x``), and fragment tests such as
      ``canonical.startswith("salary.")``/``endswith(...)`` -- these are
      string fragments, not predicate literals, and scanning them would
      flood the census with non-predicates.
    * Membership in opaque collections, dict keys/values and message
      strings outside the positions above.

    A new consumer predicate introduced only through a NOT-scanned pattern
    will not fail the census test; it must be declared/classified by hand
    (and a reviewer injecting such a pattern should expect no failure).
    """

    scanner = _SourceScanner()
    scanner.visit(ast.parse(text))
    return set(scanner.found)


def _scanned_predicates(module: object) -> set[str]:
    """Predicate literals found by :func:`scan_source` in ``module``'s source."""

    source = Path(module.__file__).read_text(encoding="utf-8")  # type: ignore[attr-defined]
    return scan_source(source)


def test_consumer_source_literals_are_declared(registry) -> None:
    """Source-scan direction: literals fed to consumer helpers in
    ``filters/impl.py`` / ``score/flags.py`` must be declared in that file's
    declared tuple and classified in the census."""

    pred_registry = _registry(registry)
    produced = set(predicate_specs())
    classified = produced | set(DERIVED_PRODUCERS) | set(DECLARED_UNIMPLEMENTED)

    filter_literals = _scanned_predicates(fmd.filters.impl)
    flag_literals = _scanned_predicates(fmd.score.flags)

    undeclared_filters = filter_literals - set(FILTER_PREDICATES)
    assert not undeclared_filters, (
        "predicate literals/constants fed to filter consumer helpers but "
        f"missing from FILTER_PREDICATES: {sorted(undeclared_filters)} — "
        "declare them in fmd/filters/impl.py FILTER_PREDICATES"
    )
    undeclared_flags = flag_literals - set(FLAGS_CONSUMED_PREDICATES)
    assert not undeclared_flags, (
        "predicate literals/constants fed to flag consumer helpers but "
        f"missing from FLAGS_CONSUMED_PREDICATES: {sorted(undeclared_flags)} — "
        "declare them via OUTCOME_PREDICATES / *_PREDICATE in fmd/score/flags.py"
    )
    for literal in filter_literals | flag_literals:
        canonical = pred_registry.canonical_for(literal)
        assert canonical is not None, f"scanned literal {literal!r} is not a registry predicate"
        assert canonical in classified, (
            f"scanned literal {literal!r} (canonical {canonical!r}) has no census classification"
        )


def test_scan_source_annassign_at_module_class_and_local_scope() -> None:
    # Module AnnAssign whose name declares it a predicate constant.
    assert scan_source('INJECTED_PREDICATE: str = "salary.median"\n') == {"salary.median"}
    # Local AnnAssign resolved when fed to a consumer helper.
    assert scan_source(
        'def f():\n    chosen: str = "placement.rate"\n    return index.all(chosen)\n'
    ) == {"placement.rate"}
    # Class-scope AnnAssign resolved inside the class body.
    assert scan_source('class C:\n    P: str = "placement.rate"\n    value = index.all(P)\n') == {
        "placement.rate"
    }


def test_scan_source_local_loop_and_unpacking_variables_fed_to_helpers() -> None:
    assert scan_source(
        'def f():\n    chosen = "salary.median"\n    return _latest_for(i, r, chosen)\n'
    ) == {"salary.median"}
    assert scan_source(
        'def f():\n    a, b = "salary.median", "placement.rate"\n'
        "    index.all(a)\n    return _claims_for(i, r, b)\n"
    ) == {"salary.median", "placement.rate"}
    assert scan_source(
        'def f():\n    for p in ("salary.median", "placement.rate"):\n        index.all(p)\n'
    ) == {"salary.median", "placement.rate"}
    assert scan_source(
        'def f():\n    for p, _n in (("salary.median", 1), ("placement.rate", 2)):\n'
        "        index.all(p)\n"
    ) == {"salary.median", "placement.rate"}
    assert scan_source(
        'PREDS = ("salary.median",)\ndef f():\n    for p in PREDS:\n        index.all(p)\n'
    ) == {"salary.median"}
    assert scan_source('def f():\n    return [index.all(p) for p in ("salary.median",)]\n') == {
        "salary.median"
    }
    assert scan_source('def f():\n    return index.all(p := "salary.median")\n') == {
        "salary.median"
    }


def test_scan_source_keyword_predicate_arguments_and_suffix_helpers() -> None:
    assert scan_source('def f():\n    return _latest_for(i, r, canonical="salary.median")\n') == {
        "salary.median"
    }
    # A canonical/predicate keyword on any call is itself the signal.
    assert scan_source('def f():\n    return lookup(predicate="placement.rate")\n') == {
        "placement.rate"
    }
    # Suffix-matched ``*_for`` helper names use the recorded predicate index.
    assert scan_source('def f():\n    return _get_latest_for(i, r, "salary.median")\n') == {
        "salary.median"
    }


def test_scan_source_attribute_call_and_renamed_compares_and_tuple_membership() -> None:
    assert scan_source('def f(claim):\n    return claim.predicate == "salary.median"\n') == {
        "salary.median"
    }
    assert scan_source(
        'def f(claim):\n    return claim.predicate in ("salary.median", "placement.rate")\n'
    ) == {"salary.median", "placement.rate"}
    assert scan_source('def f(claim):\n    return _canonical(claim) != "placement.rate"\n') == {
        "placement.rate"
    }
    assert scan_source('def f(canonical):\n    return canonical in ("salary.median",)\n') == {
        "salary.median"
    }
    # Renamed variables: provenance flows from _canonical(...) / claim.predicate.
    assert scan_source(
        'def f(claim):\n    renamed = _canonical(claim)\n    return renamed == "salary.median"\n'
    ) == {"salary.median"}
    assert scan_source(
        "def f(claim):\n    renamed = claim.predicate\n"
        '    return renamed in {"salary.median", "placement.rate"}\n'
    ) == {"salary.median", "placement.rate"}
    assert scan_source(
        'def f(canonical):\n    renamed = canonical\n    return renamed != "placement.rate"\n'
    ) == {"placement.rate"}
    # Token-bearing attribute/call shapes of any operand form.
    assert scan_source('def f(obj):\n    return obj.canonical_name == "salary.median"\n') == {
        "salary.median"
    }
    assert scan_source('def f(claim):\n    return get_predicate(claim) == "placement.rate"\n') == {
        "placement.rate"
    }
    assert scan_source(
        'def f(claim):\n    return str(claim.predicate) in ("salary.median",)\n'
    ) == {"salary.median"}


def test_scan_source_constant_folding_concat_fstring_and_subscript() -> None:
    assert scan_source('def f():\n    return index.all("salary." + "median")\n') == {
        "salary.median"
    }
    assert scan_source(
        'def f():\n    chosen = "salary." + "median"\n    return index.all(chosen)\n'
    ) == {"salary.median"}
    assert scan_source('def f():\n    return index.all(f"salary.median")\n') == {"salary.median"}
    assert scan_source(
        'SUFFIX = "median"\ndef f():\n    return index.all(f"salary.{SUFFIX}")\n'
    ) == {"salary.median"}
    assert scan_source(
        'def f():\n    chosen = "salary."\n    chosen += "median"\n    return index.all(chosen)\n'
    ) == {"salary.median"}
    assert scan_source('def f():\n    return index.all(".".join(("salary", "median")))\n') == {
        "salary.median"
    }
    assert scan_source('def f():\n    return index.all(MAP["salary.median"])\n') == {
        "salary.median"
    }
    assert scan_source('def f():\n    return index.all("xxsalary.median"[2:])\n') == {
        "salary.median"
    }


def test_scan_source_documented_not_scanned_patterns() -> None:
    # Dynamic f-string / concatenation: a part is an opaque parameter.
    assert scan_source('def f(sfx):\n    return index.all(f"salary.{sfx}")\n') == set()
    assert scan_source('def f(sfx):\n    return index.all("salary." + sfx)\n') == set()
    # Comparison against an opaque variable is not a predicate literal.
    assert scan_source('def f(value):\n    return value == "salary.median"\n') == set()
    # Fragment tests are not predicate literals.
    assert scan_source('def f(canonical):\n    return canonical.startswith("salary.")\n') == set()
    # Arbitrary new helper name with no canonical/predicate keyword.
    assert scan_source('def f():\n    return _mystery_helper(index, "salary.median")\n') == set()


def test_seats_intake_plausibility_band_rejects_out_of_band() -> None:
    """CR-44: seats.intake carries the sibling seat bands' sanity range.

    Evidence class: VERIFY — bounds follow the sibling seat bands
    (seats.total/admitted/quotas at 1-5000 / 0-5000) and the observed
    drained13 claims (11 claims, values 15-20). 5000 is a plausibility
    ceiling, not an expected range; tighten only on corpus evidence.
    """

    from fmd.extract.schemas import SeatMatrix
    from fmd.extract.schemas.base import ExtractedField
    from fmd.extract.validate import Bands, validate_document

    bands = Bands.load()
    band = bands.band("seats.intake")
    assert band is not None
    assert band.contains(20)
    assert not band.contains(99_999)
    assert not band.contains(0)

    text = "Sanctioned intake: 99999\n"
    document = SeatMatrix(intake=ExtractedField(quote="Sanctioned intake: 99999"))
    result = validate_document(document, text, extraction_id=1, entity_id=2, observed_at=OBSERVED)
    rejection = next(item for item in result.rejections if item.field == "intake")
    assert rejection.reason == "out_of_band"
