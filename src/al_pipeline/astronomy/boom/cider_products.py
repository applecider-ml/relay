"""Interpret stored AppleCiDEr products without granting acquisition readiness.

This is a diagnostic adapter until prediction-level artifact/preprocessing
provenance and authorization of the intended execution path are established.
No caller-supplied boolean or expected LFS hash can upgrade these facts.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math

from al_pipeline.core.capabilities import (
    AssessmentPhase, AvailabilityState, CapabilityContext, IssueReason,
    ModelIdentity, ModelProduct, ProductProvenance, ProductSource, WorkflowCapability,
)
from .capabilities import (
    CIDER_CLASS_NAMES, CIDER_FUSION_SPEC, cider_fusion_discovery_context,
)
from .retrieval import ALL_OBSERVED, AlertIdentity, RetrievalSnapshot


@dataclass(frozen=True, slots=True)
class CiderPrediction:
    identity: AlertIdentity
    alpha: tuple[float, ...]
    raw_probabilities: tuple[float, ...]
    operational_probabilities: tuple[float, ...] | None
    operational_issue: str | None
    n_detections_used: int
    horizon_days: float
    modalities: tuple[tuple[str, bool], ...]
    # Preserve the operational abstention status; do not use it as a filter.
    abstain_completely: bool | None


@dataclass(frozen=True, slots=True)
class AlertAssessment:
    identity: AlertIdentity
    issue: str | None
    prediction: CiderPrediction | None


def _number(x: object) -> bool:
    try:
        return type(x) in (int, float) and math.isfinite(x)
    except OverflowError:
        return False


def _vector(value: object, *, positive: bool) -> tuple[float, ...] | None:
    if not isinstance(value, Mapping) or set(value) != set(CIDER_CLASS_NAMES):
        return None
    values = tuple(value[c] for c in CIDER_CLASS_NAMES)
    if not all(_number(v) and (v > 0 if positive else 0 <= v <= 1) for v in values):
        return None
    return tuple(float(v) for v in values)


def _sum(values: tuple[float, ...]) -> float:
    try:
        return math.fsum(values)
    except OverflowError:
        return math.inf


def assess_alert(identity: AlertIdentity, products: Mapping) -> AlertAssessment:
    """Validate reported semantics and numerical products, not exact provenance."""
    def reject(issue: str) -> AlertAssessment:
        return AlertAssessment(identity, issue, None)

    outputs = products.get("applecider_outputs")
    if not isinstance(outputs, Mapping) or "alpha" not in outputs:
        return reject("missing_alpha")
    if (outputs.get("model") != CIDER_FUSION_SPEC.model_id
            or outputs.get("model_version") != "prod8_mid"):
        return reject("model_mismatch_or_missing")
    if outputs.get("taxonomy_version") != CIDER_FUSION_SPEC.taxonomy_id:
        return reject("taxonomy_mismatch_or_missing")
    alpha = _vector(outputs["alpha"], positive=True)
    if alpha is None:
        return reject("invalid_alpha")
    total = _sum(alpha)
    if not math.isfinite(total) or total <= 0:
        return reject("invalid_alpha_total")
    raw = tuple(v / total for v in alpha)
    if not math.isclose(_sum(raw), 1.0, rel_tol=0, abs_tol=1e-12):
        return reject("invalid_raw_probabilities")
    modalities = outputs.get("modalities_used")
    required = ("photometry", "science_stamp", "reference_stamp", "metadata")
    if (not isinstance(modalities, Mapping)
            or any(modalities.get(key) is not True for key in required)
            or modalities.get("redshift") is not False
            or any(type(v) is not bool for v in modalities.values())):
        return reject("modality_metadata_mismatch_or_missing")
    n = outputs.get("n_detections_used")
    horizon = outputs.get("horizon_days")
    if type(n) is not int or n < 2 or not _number(horizon) or horizon != 100:
        return reject("photometry_metadata_mismatch_or_missing")

    fusion = products.get("applecider_fusion")
    operational = None
    abstain = None
    issue = "missing_operational_probabilities"
    if isinstance(fusion, Mapping):
        if type(fusion.get("abstain_completely")) is bool:
            abstain = fusion["abstain_completely"]
        if "class_probabilities" in fusion:
            operational = _vector(fusion["class_probabilities"], positive=False)
            if operational is None or not math.isclose(
                _sum(operational), 1.0, rel_tol=0, abs_tol=1e-6,
            ):
                operational = None
                issue = "invalid_operational_probabilities"
            else:
                issue = None
    prediction = CiderPrediction(identity, alpha, raw, operational, issue, n, float(horizon),
                                 tuple(sorted(modalities.items())), abstain)
    return AlertAssessment(identity, None, prediction)


@dataclass(frozen=True, slots=True)
class DiagnosticCandidate:
    prediction: CiderPrediction
    latest_in_scope: AlertIdentity
    latest_observed: AlertIdentity | None
    label_status: str = "unknown"


@dataclass(frozen=True, slots=True)
class CiderCandidatePreview:
    """Deterministic object-level preview; not a validated acquisition snapshot."""
    retrieval_snapshot_id: str
    population: str
    assessments: tuple[AlertAssessment, ...]
    candidates: tuple[DiagnosticCandidate, ...]
    excluded_objects: tuple[str, ...]

    @property
    def snapshot_id(self) -> str:
        body = {"schema_version": 1, "kind": "cider_diagnostic_preview",
                "provenance": "unverified", **asdict(self)}
        return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"),
                                         allow_nan=False).encode()).hexdigest()

    @property
    def issue_counts(self) -> dict[str, int]:
        return dict(Counter(a.issue for a in self.assessments if a.issue is not None))

    def capability_context(self, *, requested_budget: int) -> CapabilityContext:
        """Report real diagnostic coverage, but leave all execution routes blocked."""
        base = cider_fusion_discovery_context()
        count = len(self.candidates)
        identity = ModelIdentity(model_id=CIDER_FUSION_SPEC.model_id, model_version="prod8_mid")
        snapshot_id = self.snapshot_id
        facts = []
        for fact in base.availability:
            cap = fact.capability
            if cap == WorkflowCapability.CANDIDATE_SNAPSHOT:
                facts.append(replace(fact, reason=IssueReason.UNKNOWN_PROVENANCE,
                                     object_count=count,
                                     provenance=ProductProvenance(snapshot_id=snapshot_id)))
            elif fact.source == ProductSource.STORED and cap in (
                ModelProduct.RAW_PROBABILITIES, ModelProduct.DIRICHLET_CONCENTRATIONS,
                ModelProduct.CALIBRATED_PROBABILITIES,
            ):
                coverage = count if cap != ModelProduct.CALIBRATED_PROBABILITIES else sum(
                    c.prediction.operational_probabilities is not None for c in self.candidates
                )
                convention = {ModelProduct.RAW_PROBABILITIES: "raw",
                              ModelProduct.CALIBRATED_PROBABILITIES: "operational"}.get(cap)
                facts.append(replace(
                    fact, state=AvailabilityState.UNVERIFIED,
                    reason=IssueReason.UNKNOWN_PROVENANCE, object_count=coverage,
                    provenance=ProductProvenance(model=identity,
                                                 taxonomy_id=CIDER_FUSION_SPEC.taxonomy_id,
                                                 class_names=CIDER_CLASS_NAMES,
                                                 probability_convention=convention,
                                                 snapshot_id=snapshot_id),
                ))
            else:
                facts.append(fact)
        return replace(base, availability=tuple(facts), snapshot_id=snapshot_id,
                       candidate_count=count, requested_budget=requested_budget,
                       phase=AssessmentPhase.PREFLIGHT)


def build_cider_preview(snapshot: RetrievalSnapshot) -> CiderCandidatePreview:
    """Choose latest numerically/semantically valid prediction within scope.

    Exact compatibility is not established, so no acquisition-ready rows are
    produced. A targeted snapshot cannot determine the latest observed alert
    outside its product filter. The full snapshot can, within its window.
    """
    if "applecider_outputs" not in snapshot.product_fields:
        raise ValueError("Snapshot did not request AppleCiDEr outputs.")
    assessments = tuple(assess_alert(a.identity, a.products) for a in snapshot.alerts)
    groups: dict[str, list[AlertAssessment]] = {}
    for assessment in assessments:
        groups.setdefault(assessment.identity.object_id, []).append(assessment)
    candidates = []
    excluded = []
    for object_id, rows in sorted(groups.items()):
        rows.sort(key=lambda a: (a.identity.jd, a.identity.candid), reverse=True)
        best = next((a.prediction for a in rows if a.prediction is not None), None)
        if best is None:
            excluded.append(object_id)
            continue
        latest = rows[0].identity
        candidates.append(DiagnosticCandidate(best, latest,
                                              latest if snapshot.population == ALL_OBSERVED else None))
    return CiderCandidatePreview(snapshot.snapshot_id, snapshot.population, assessments,
                                 tuple(candidates), tuple(excluded))
