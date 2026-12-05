"""Bounded, read-only acquisition execution over frozen diagnostic inputs.

No network, inference, campaign mutation or validated execution is enabled by
this module. Providers are trusted application code, not user-selected paths
or endpoints; a content fingerprint is not an authorization attestation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import math
import os
from pathlib import Path
import platform
from time import perf_counter
from typing import Callable, Protocol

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
from .freshness import (
    FreshnessConflict, FreshnessRead, FreshnessReport, FreshnessRequirements,
    ObservationLookup, assess_freshness, compare_reads, validate_lookup,
)
from .retrieval import (
    ALL_OBSERVED, CIDER_ALPHA_PRESENT, AlertIdentity, RetrievalConfig,
    RetrievalSnapshot, RetrievedAlert, _source_url, _validate_fields,
)


class ExecutionError(RuntimeError):
    """An execution rejection with a stable code and optional scientific report."""

    def __init__(self, code: str, message: str, *, report: CompatibilityReport | None = None,
                 freshness: FreshnessReport | None = None):
        super().__init__(message)
        self.code = code
        self.report = report
        self.freshness = freshness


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
    if request.policy_parameters_json != "{}" or request.filters_json != "{}":
        raise ExecutionError("unsupported_configuration", "Requested parameters or filters are not enabled.")
    try:
        requirements = FreshnessRequirements.from_request(request)
    except (ValueError, TypeError):
        raise ExecutionError("unsupported_configuration", "Invalid freshness requirements.") from None
    if requirements is not None and requirements.evaluation_jd - request.start_jd > limits.max_window_days:
        raise ExecutionError("window_limit", "Freshness lookup window exceeds the execution limit.")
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


@dataclass(frozen=True, slots=True)
class FrozenFreshnessProvider:
    """Two observed-consistent reads; replay requires no network or new clock."""

    first: FreshnessRead
    accepted: FreshnessRead
    rejected_pair_ids: tuple[tuple[str, str], ...] = ()

    def get_snapshot(self, request: AcquisitionRequest) -> RetrievalSnapshot:
        _check_scope(request, self.accepted.snapshot)
        return self.accepted.snapshot

    def save(self, directory: str | Path) -> None:
        """Exclusive local bundle; manifest written last, no broker publication."""
        directory = Path(directory)
        directory.mkdir(mode=0o700)
        self.first.snapshot.save(directory / "first.json")
        self.accepted.snapshot.save(directory / "accepted.json")
        body = {"schema_version": 1, "kind": "boom_frozen_freshness",
                "first_snapshot_id": self.first.snapshot.snapshot_id,
                "accepted_snapshot_id": self.accepted.snapshot.snapshot_id,
                "first_lookup": asdict(self.first.observations),
                "accepted_lookup": asdict(self.accepted.observations),
                "rejected_pair_ids": self.rejected_pair_ids}
        with os.fdopen(os.open(directory / "manifest.json", os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                               0o600), "w", encoding="utf-8") as handle:
            handle.write(canonical_json({**body, "bundle_id": fingerprint(body)}) + "\n")

    @classmethod
    def load(cls, directory: str | Path) -> FrozenFreshnessProvider:
        """Read a complete bundle; run_acquisition revalidates the evidence."""
        directory = Path(directory)
        body = _read_json((directory / "manifest.json").read_text(encoding="utf-8"))
        if not isinstance(body, dict):
            raise ValueError("Malformed freshness bundle.")
        claimed = body.pop("bundle_id", None)
        if (claimed != fingerprint(body) or body.get("schema_version") != 1
                or body.get("kind") != "boom_frozen_freshness"):
            raise ValueError("Invalid freshness bundle fingerprint or schema.")

        def load_read(name: str) -> FreshnessRead:
            snapshot = RetrievalSnapshot.load(directory / f"{name}.json")
            if snapshot.snapshot_id != body[f"{name}_snapshot_id"]:
                raise ValueError("Freshness bundle references a different snapshot.")
            lookup = dict(body[f"{name}_lookup"])
            lookup["object_ids"] = tuple(lookup["object_ids"])
            lookup["identities"] = tuple(AlertIdentity(**row) for row in lookup["identities"])
            return FreshnessRead(snapshot, ObservationLookup(**lookup))

        rejected = tuple(tuple(pair) for pair in body["rejected_pair_ids"])
        return cls(load_read("first"), load_read("accepted"), rejected)


def _check_freshness_pair(request: AcquisitionRequest, requirements: FreshnessRequirements,
                          provider: FrozenFreshnessProvider, limits: ExecutionLimits) -> None:
    if (not isinstance(provider.rejected_pair_ids, tuple) or len(provider.rejected_pair_ids) > 1
            or any(not isinstance(pair, tuple) or len(pair) != 2 or any(
                not isinstance(item, str) or len(item) != 64
                or any(c not in "0123456789abcdef" for c in item) for item in pair
            ) for pair in provider.rejected_pair_ids)):
        raise ExecutionError("invalid_freshness_evidence", "Invalid reconciliation metadata.")
    for read in (provider.first, provider.accepted):
        if not isinstance(read, FreshnessRead):
            raise ExecutionError("invalid_freshness_evidence", "Missing freshness read.")
        _validate_snapshot(request, read.snapshot, limits)
        try:
            validate_lookup(request, requirements, read, max_alerts=limits.max_alerts)
        except FreshnessConflict:
            raise
        except (ValueError, TypeError, RuntimeError, AttributeError, OverflowError):
            raise ExecutionError("invalid_freshness_evidence", "Invalid observation lookup evidence.") from None
    if provider.first.read_id == provider.accepted.read_id:
        raise ExecutionError("invalid_freshness_evidence", "Two independently collected reads are required.")
    compare_reads(provider.first, provider.accepted)


def reconcile_freshness(request: AcquisitionRequest, *, read: Callable[[], FreshnessRead],
                        limits: ExecutionLimits) -> FrozenFreshnessProvider:
    """Freeze two agreeing reads, with at most one complete reconciliation pass.

    Provider/transport/resource failure is terminal. Only detected scientific
    inconsistency permits the second pair. The trusted reader owns cumulative
    I/O budgets; this function bounds the number of logical reads.
    """
    _check_request(request, limits)
    requirements = FreshnessRequirements.from_request(request)
    if requirements is None:
        raise ExecutionError("freshness_required", "Explicit freshness requirements are necessary.")
    rejected: tuple[tuple[str, str], ...] = ()
    for _ in range(2):
        try:
            first, second = read(), read()
        except ExecutionError:
            raise
        except Exception:
            raise ExecutionError("freshness_provider_failed", "Freshness collection failed or exceeded its limits.") from None
        provider = FrozenFreshnessProvider(first, second, rejected)
        try:
            _check_freshness_pair(request, requirements, provider, limits)
        except FreshnessConflict as exc:
            if rejected:
                raise ExecutionError("freshness_inconsistent",
                                     f"Freshness remains inconsistent after reconciliation: {exc}") from None
            rejected = ((first.read_id, second.read_id),)
            continue
        return provider
    raise AssertionError("Unreachable reconciliation state.")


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
    freshness: FreshnessReport | None = None

    @property
    def scientific_id(self) -> str:
        body = {"request_id": self.request.request_id,
                "diagnostic_result_id": self.ranking.result_id}
        if self.freshness is not None:
            body["freshness_id"] = self.freshness.to_dict()["freshness_id"]
        return fingerprint(body)

    def _body(self) -> dict:
        body = {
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

        if self.freshness is not None:
            body["schema_version"] = 2
            body["freshness_status"] = "assessed_nontransactional"
            body["freshness"] = self.freshness.to_dict()
            body["population_counts"]["freshness_excluded_objects"] = sum(
                bool(row.exclusion_reasons) for row in self.freshness.rows
            )
        return body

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
                    on_prepared: Callable[[RetrievalSnapshot, CiderCandidatePreview,
                                           FreshnessReport | None], None] | None = None,
                    ) -> AcquisitionExecution:
    """Execute a bounded frozen diagnostic, never a committed acquisition.

    Only the existing AppleCiDEr diagnostic adapter is registered. Future
    providers may extend this boundary after their scientific/permission gates.
    Limits reject whole requests, never truncate a scientific population.
    """
    started = perf_counter()
    timings: dict[str, float] = {}
    _check_request(request, limits)
    timings["request_validation"] = perf_counter() - started
    requirements = FreshnessRequirements.from_request(request)
    if requirements is not None and not isinstance(provider, FrozenFreshnessProvider):
        raise ExecutionError("freshness_unknown", "Freshness-required execution needs frozen observation evidence.")
    stage = perf_counter()
    try:
        snapshot = provider.accepted.snapshot if requirements is not None else provider.get_snapshot(request)
    except ExecutionError:
        raise
    except Exception:
        raise ExecutionError("provider_failed", "Frozen snapshot provider failed.") from None
    timings["snapshot_provider"] = perf_counter() - stage
    stage = perf_counter()
    _validate_snapshot(request, snapshot, limits)
    timings["snapshot_validation"] = perf_counter() - stage
    if requirements is not None:
        stage = perf_counter()
        try:
            _check_freshness_pair(request, requirements, provider, limits)
        except FreshnessConflict as exc:
            raise ExecutionError("freshness_inconsistent", f"Frozen freshness evidence disagrees: {exc}") from None
        timings["freshness_evidence_validation"] = perf_counter() - stage
    stage = perf_counter()
    try:
        preview = build_cider_preview(snapshot)
    except (ValueError, TypeError, RuntimeError, OverflowError):
        raise ExecutionError("preparation_failed", "Unable to prepare diagnostic candidates.") from None
    timings["candidate_preparation"] = perf_counter() - stage
    count = len(preview.candidates)
    if count > limits.max_candidates:
        raise ExecutionError("candidate_limit", "Candidate population exceeds the execution limit.")
    freshness = None
    if requirements is not None:
        stage = perf_counter()
        freshness = assess_freshness(requirements, provider.first, provider.accepted, preview,
                                     rejected_pair_ids=provider.rejected_pair_ids)
        excluded_ids = {row.object_id for row in freshness.rows if row.exclusion_reasons}
        preview = replace(preview, candidates=tuple(
            c for c in preview.candidates if c.prediction.identity.object_id not in excluded_ids
        ), excluded_objects=tuple(sorted(set(preview.excluded_objects) | excluded_ids)))
        count = len(preview.candidates)
        timings["freshness_assessment"] = perf_counter() - stage
    if request.policy not in BASELINE_POLICIES or request.budget > count:
        report = assess_compatibility(
            request.policy, preview.capability_context(requested_budget=request.budget),
            registry=baseline_policy_registry(),
        )
        if request.policy not in BASELINE_POLICIES:
            raise ExecutionError("unsupported_policy", "Policy has no enabled diagnostic runner.", report=report,
                                 freshness=freshness)
        raise ExecutionError("insufficient_candidates",
                             f"Requested budget exceeds diagnostic candidates (N={count}).",
                             report=report, freshness=freshness)
    if on_prepared is not None:
        # Trusted service boundary: durable input acceptance precedes scoring.
        # Waiting for the caller is included in elapsed time, not scoring time.
        stage = perf_counter()
        on_prepared(snapshot, preview, freshness)
        timings["prepared_handoff"] = perf_counter() - stage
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
        tuple(timings.items()), perf_counter() - started, attempt, freshness,
    )
