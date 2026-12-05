"""Bounded, read-only acquisition execution over frozen diagnostic fixtures.

No network, inference, campaign mutation or validated execution is enabled by
this module. Providers are trusted application code, not user-selected paths
or endpoints; a content fingerprint is not an authorization attestation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import os
from pathlib import Path
import platform
from time import perf_counter
from typing import Protocol

from al_pipeline import __version__ as relay_version
from al_pipeline.core.capabilities import (
    CompatibilityReport, CompatibilityStatus, assess_compatibility,
)

from .baseline_acquisition import (
    BASELINE_POLICIES, DiagnosticRanking, RankedObject, _rank_prepared_cider_diagnostic,
    baseline_policy_registry,
)
from .capabilities import CIDER_CLASS_NAMES, CIDER_FUSION_SPEC
from .cider_products import CiderCandidatePreview, build_cider_preview
from .execution_contract import (
    AcquisitionRequest, AttemptIdentity, ExecutionLimits, canonical_json, fingerprint, _read_json,
)
from .retrieval import (
    ALL_OBSERVED, CIDER_ALPHA_PRESENT, AlertIdentity, RetrievalConfig,
    RetrievalSnapshot, RetrievedAlert, _source_url, _validate_fields,
)


class ExecutionError(RuntimeError):
    """An execution rejection with a stable code and optional scientific report."""

    def __init__(self, code: str, message: str, *, report: CompatibilityReport | None = None):
        super().__init__(message)
        self.code = code
        self.report = report


class SnapshotProvider(Protocol):
    """Return an already frozen, authorized-for-local-use diagnostic snapshot.

    Implementations must not expand the requested scope. This is a trusted
    adapter interface, not a sandbox for untrusted provider implementations.
    """

    def get_snapshot(self, request: AcquisitionRequest) -> RetrievalSnapshot: ...


@dataclass(frozen=True, slots=True)
class FrozenSnapshotProvider:
    snapshot: RetrievalSnapshot

    def get_snapshot(self, request: AcquisitionRequest) -> RetrievalSnapshot:
        _check_scope(request, self.snapshot)
        return self.snapshot


def _check_scope(request: AcquisitionRequest, snapshot: RetrievalSnapshot) -> None:
    if (snapshot.config.start_jd, snapshot.config.end_jd, snapshot.population) != (
        request.start_jd, request.end_jd, request.population,
    ):
        raise ExecutionError("scope_mismatch", "Frozen snapshot differs from requested scope.")


def _check_request(request: AcquisitionRequest, limits: ExecutionLimits) -> None:
    if request.execution_mode != "diagnostic":
        # Do not call the diagnostic implementation as a fallback. The existing
        # execute_validated_baseline gate remains unchanged.
        raise ExecutionError("validated_unavailable", "Validated acquisition is not enabled.")
    if (request.survey, request.model_id, request.model_version, request.taxonomy_id) != (
        "ZTF", CIDER_FUSION_SPEC.model_id, "prod8_mid", CIDER_FUSION_SPEC.taxonomy_id,
    ):
        raise ExecutionError("unsupported_model", "No diagnostic adapter for this model or survey.")
    if request.population not in (ALL_OBSERVED, CIDER_ALPHA_PRESENT):
        raise ExecutionError("unsupported_population", "Unsupported diagnostic population scope.")
    if (request.policy_parameters_json != "{}" or request.filters_json != "{}"
            or request.freshness_requirements_json != "{}"):
        raise ExecutionError("unsupported_configuration", "Requested parameters or filters are not enabled.")
    if request.campaign_id is not None or request.programme_id is not None:
        raise ExecutionError("context_unavailable", "Campaign and programme execution are not enabled.")
    try:
        baseline_policy_registry().get_policy(request.policy)
    except KeyError:
        raise ExecutionError("unknown_policy", "Unknown acquisition policy.") from None
    if request.policy in BASELINE_POLICIES:
        if (request.policy == "random") != (request.seed is not None):
            raise ExecutionError("invalid_seed", "Only random ranking requires and accepts a seed.")
    if request.end_jd - request.start_jd > limits.max_window_days:
        raise ExecutionError("window_limit", "Requested observation window exceeds the execution limit.")
    if request.budget > limits.max_budget:
        raise ExecutionError("budget_limit", "Requested budget exceeds the execution limit.")


def _validate_snapshot(request: AcquisitionRequest, snapshot: RetrievalSnapshot,
                       limits: ExecutionLimits) -> None:
    if not isinstance(snapshot, RetrievalSnapshot):
        raise ExecutionError("invalid_snapshot", "Provider did not return a retrieval snapshot.")
    if not isinstance(snapshot.config, RetrievalConfig) or not isinstance(snapshot.alerts, tuple):
        raise ExecutionError("invalid_snapshot", "Invalid frozen snapshot structure.")
    _check_scope(request, snapshot)
    if len(snapshot.alerts) > min(limits.max_alerts, snapshot.config.max_alerts):
        raise ExecutionError("alert_limit", "Frozen alert population exceeds the execution limit.")
    fields = snapshot.product_fields
    try:
        if not isinstance(fields, tuple) or fields != _validate_fields(fields):
            raise ValueError
        if _source_url(snapshot.broker_url) != snapshot.broker_url:
            raise ValueError
    except (ValueError, TypeError, AttributeError):
        raise ExecutionError("invalid_snapshot", "Invalid snapshot declaration.") from None
    if "applecider_outputs" not in fields:
        raise ExecutionError("missing_products", "Snapshot lacks requested AppleCiDEr outputs.")
    previous = 0
    for alert in snapshot.alerts:
        if not isinstance(alert, RetrievedAlert) or not isinstance(alert.identity, AlertIdentity):
            raise ExecutionError("invalid_snapshot", "Invalid frozen alert structure.")
        i = alert.identity
        # In-memory fixtures can bypass RetrievalSnapshot.load's validation.
        try:
            identity = AlertIdentity.from_row({
                "_id": i.candid, "objectId": i.object_id,
                "candidate": {"jd": i.jd, "programid": i.program_id},
                "updated_at": i.updated_at, "enrichment_set": i.enrichment_set,
            })
            if not isinstance(alert.products_json, str):
                raise ValueError
            products = _read_json(alert.products_json)
            if identity != i or not isinstance(products, dict) or not set(products) <= set(fields):
                raise ValueError
            if snapshot.population == CIDER_ALPHA_PRESENT:
                outputs = products.get("applecider_outputs")
                if not isinstance(outputs, dict) or "alpha" not in outputs:
                    raise ValueError
            # Canonical serialization rejects nonfinite values in any retained product.
            canonical_json(products)
        except (ValueError, TypeError, AttributeError, RuntimeError, OverflowError):
            raise ExecutionError("invalid_snapshot", "Malformed frozen alert identity or products.") from None
        if i.candid <= previous or not request.start_jd <= i.jd < request.end_jd:
            raise ExecutionError("invalid_snapshot", "Duplicate, unordered or out-of-scope alert.")
        previous = i.candid


def _validate_selection(request: AcquisitionRequest, snapshot: RetrievalSnapshot,
                        preview: CiderCandidatePreview, ranking: DiagnosticRanking) -> None:
    candidates = preview.candidates
    ids = [c.prediction.identity.object_id for c in candidates]
    if ids != sorted(set(ids)):
        raise ExecutionError("invalid_candidates", "Candidates are not unique and canonically ordered.")
    if not isinstance(ranking, DiagnosticRanking):
        raise ExecutionError("invalid_result", "Runner did not return a diagnostic ranking.")
    if (ranking.retrieval_snapshot_id != snapshot.snapshot_id
            or ranking.candidate_preview_id != preview.snapshot_id
            or ranking.population != request.population
            or ranking.policy != request.policy or ranking.seed != request.seed
            or ranking.budget != request.budget or ranking.candidate_count != len(candidates)
            or not isinstance(ranking.selected, tuple)
            or len(ranking.selected) != request.budget
            or not isinstance(ranking.preflight, CompatibilityReport)
            or ranking.preflight.status == CompatibilityStatus.READY):
        raise ExecutionError("invalid_result", "Ranking metadata does not match the execution input.")
    seen: set[str] = set()
    previous_key: tuple[float, int] | None = None
    for rank, row in enumerate(ranking.selected, start=1):
        if not isinstance(row, RankedObject):
            raise ExecutionError("invalid_result", "Runner returned an invalid selection row.")
        index = row.candidate_index
        if type(index) is not int or not 0 <= index < len(candidates):
            raise ExecutionError("invalid_result", "Ranking contains an invalid candidate index.")
        candidate = candidates[index]
        if (type(row.rank) is not int or row.rank != rank
                or row.identity != candidate.prediction.identity
                or row.identity.object_id in seen or type(row.score) not in (int, float)
                or not math.isfinite(row.score)
                or row.label_status != "unknown" or row.latest_observed != candidate.latest_observed
                or row.raw_predicted_class not in CIDER_CLASS_NAMES
                or type(row.raw_max_probability) not in (int, float)
                or not math.isfinite(row.raw_max_probability)
                or row.raw_max_probability != max(candidate.prediction.raw_probabilities)):
            raise ExecutionError("invalid_result", "Ranking contains an invalid or misaligned selection.")
        # Argmax ties retain the declared class ordering.
        raw = candidate.prediction.raw_probabilities
        if row.raw_predicted_class != CIDER_CLASS_NAMES[raw.index(max(raw))]:
            raise ExecutionError("invalid_result", "Ranking prediction does not match the frozen candidate.")
        key = (-row.score, index)
        if previous_key is not None and key < previous_key:
            raise ExecutionError("invalid_result", "Ranking order or tie-breaking is invalid.")
        previous_key = key
        seen.add(row.identity.object_id)


@dataclass(frozen=True, slots=True)
class AcquisitionExecution:
    """Execution envelope around the existing immutable diagnostic ranking.

    The scientific fingerprint excludes wall-clock timing and attempt identity.
    The envelope fingerprint includes them. Neither proves permission or model
    provenance; no validated acquisition or label transition has occurred.
    """

    request: AcquisitionRequest
    ranking: DiagnosticRanking
    alert_count: int
    observed_object_count: int
    excluded_object_count: int
    alert_issue_counts: tuple[tuple[str, int], ...]
    stage_seconds: tuple[tuple[str, float], ...]
    elapsed_seconds: float
    attempt: AttemptIdentity | None = None

    @property
    def scientific_id(self) -> str:
        return fingerprint({"request_id": self.request.request_id,
                            "diagnostic_result_id": self.ranking.result_id})

    def _body(self) -> dict:
        return {
            "schema_version": 1,
            "kind": "boom_diagnostic_execution",
            "validated_acquisition": False,
            "freshness_status": "unassessed",
            "scientific_id": self.scientific_id,
            "request_id": self.request.request_id,
            "request": self.request.to_dict(),
            "ranking": self.ranking.to_dict(),
            "population_counts": {"alerts": self.alert_count,
                                  "objects_in_retrieval_scope": self.observed_object_count,
                                  "diagnostic_candidates": self.ranking.candidate_count,
                                  "excluded_objects": self.excluded_object_count,
                                  "requested_budget": self.request.budget,
                                  "returned": len(self.ranking.selected)},
            "alert_issue_counts": dict(self.alert_issue_counts),
            "stage_seconds": dict(self.stage_seconds),
            "software": {"relay_version": relay_version, "python_version": platform.python_version(),
                         "numpy_version": self.ranking.numpy_version},
            "elapsed_seconds": self.elapsed_seconds,
            "attempt": None if self.attempt is None else asdict(self.attempt),
        }

    def to_dict(self) -> dict:
        body = self._body()
        return {**body, "artifact_id": fingerprint(body)}

    def save(self, path: str | Path) -> None:
        """Write a private local envelope exclusively; do not overwrite artifacts."""
        data = canonical_json(self.to_dict()) + "\n"
        path = Path(path)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(data)
        except BaseException:
            path.unlink(missing_ok=True)
            raise


def run_acquisition(request: AcquisitionRequest, *, provider: SnapshotProvider,
                    limits: ExecutionLimits, attempt: AttemptIdentity | None = None,
                    ) -> AcquisitionExecution:
    """Execute a bounded fixture diagnostic, never a live acquisition.

    Only the existing AppleCiDEr diagnostic adapter is registered. Future
    providers may extend this boundary after their scientific/permission gates.
    Limits reject whole requests, never truncate a scientific population.
    """
    started = perf_counter()
    timings: dict[str, float] = {}
    _check_request(request, limits)
    timings["request_validation"] = perf_counter() - started
    stage = perf_counter()
    try:
        snapshot = provider.get_snapshot(request)
    except ExecutionError:
        raise
    except Exception:
        raise ExecutionError("provider_failed", "Frozen snapshot provider failed.") from None
    timings["snapshot_provider"] = perf_counter() - stage
    stage = perf_counter()
    _validate_snapshot(request, snapshot, limits)
    timings["snapshot_validation"] = perf_counter() - stage
    stage = perf_counter()
    try:
        preview = build_cider_preview(snapshot)
    except (ValueError, TypeError, RuntimeError, OverflowError):
        raise ExecutionError("preparation_failed", "Unable to prepare diagnostic candidates.") from None
    timings["candidate_preparation"] = perf_counter() - stage
    count = len(preview.candidates)
    if count > limits.max_candidates:
        raise ExecutionError("candidate_limit", "Candidate population exceeds the execution limit.")
    if request.policy not in BASELINE_POLICIES or request.budget > count:
        report = assess_compatibility(
            request.policy, preview.capability_context(requested_budget=request.budget),
            registry=baseline_policy_registry(),
        )
        if request.policy not in BASELINE_POLICIES:
            raise ExecutionError("unsupported_policy", "Policy has no enabled diagnostic runner.", report=report)
        raise ExecutionError("insufficient_candidates", "Requested budget exceeds diagnostic candidates.", report=report)
    try:
        ranking = _rank_prepared_cider_diagnostic(
            snapshot, preview, policy=request.policy, budget=request.budget,
            seed=request.seed, timings=timings,
        )
    except (ValueError, TypeError, RuntimeError, OverflowError):
        raise ExecutionError("ranking_failed", "Diagnostic ranking failed.") from None
    stage = perf_counter()
    try:
        _validate_selection(request, snapshot, preview, ranking)
    except ExecutionError:
        raise
    except (ValueError, TypeError, AttributeError, OverflowError):
        raise ExecutionError("invalid_result", "Malformed diagnostic ranking.") from None
    observed = snapshot.object_count
    excluded = len(preview.excluded_objects)
    if observed != count + excluded:
        raise ExecutionError("invalid_candidates", "Diagnostic population counts do not reconcile.")
    issues = tuple(sorted(preview.issue_counts.items()))
    timings["result_validation"] = perf_counter() - stage
    return AcquisitionExecution(
        request, ranking, len(snapshot.alerts), observed, excluded, issues,
        tuple(timings.items()), perf_counter() - started, attempt,
    )
