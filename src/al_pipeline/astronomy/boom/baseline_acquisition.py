"""Read-only baseline rankings on frozen BOOM AppleCiDEr snapshots.

Diagnostic rankings are deliberately separate from validated acquisition. The
current adapter cannot establish prediction-level provenance or campaign state.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from al_pipeline.core.capabilities import (
    DEFAULT_POLICY_REGISTRY, CompatibilityReport, ImplementationStatus,
    PolicyRegistry, assess_compatibility,
)
from al_pipeline.core.loop import ActiveLearningLoop
from al_pipeline.core.pool import Pool
from al_pipeline.core.scoring.entropy import EntropyScorer
from al_pipeline.core.scoring.margin import MarginScorer
from al_pipeline.core.scoring.random import RandomScorer
from al_pipeline.core.selection import TopKSelector
from al_pipeline.core.types import ClassificationPredictions

from .capabilities import CIDER_CLASS_NAMES
from .cider_products import CiderCandidatePreview, build_cider_preview
from .retrieval import AlertIdentity, RetrievalSnapshot

BASELINE_POLICIES = ("random", "entropy", "margin")


def baseline_policy_registry() -> PolicyRegistry:
    """Report this integration implementation without changing core defaults.

    IMPLEMENTED is not VALIDATED; the diagnostic execution path cannot certify
    the missing model provenance or confer authorization to acquire labels.
    """
    return PolicyRegistry(tuple(
        replace(p, implementation=ImplementationStatus.IMPLEMENTED)
        if p.policy_id in BASELINE_POLICIES else p
        for p in DEFAULT_POLICY_REGISTRY.list_policies()
    ))


def _validate_request(policy: str, budget: int) -> None:
    if policy not in BASELINE_POLICIES:
        raise ValueError("Only random, entropy and margin are supported here.")
    if type(budget) is not int or budget <= 0:
        raise ValueError("Budget must be a positive integer.")


def _validate_ranking_request(policy: str, budget: int, seed: int | None) -> None:
    _validate_request(policy, budget)
    if policy == "random":
        if type(seed) is not int or seed < 0:
            raise ValueError("Random ranking requires an explicit nonnegative integer seed.")
    elif seed is not None:
        raise ValueError("Only random ranking accepts a seed.")


def _preflight(preview: CiderCandidatePreview, policy: str, budget: int) -> CompatibilityReport:
    return assess_compatibility(policy, preview.capability_context(requested_budget=budget),
                                registry=baseline_policy_registry())


def baseline_preflight(snapshot: RetrievalSnapshot, *, policy: str, budget: int
                       ) -> CompatibilityReport:
    """Assess actual snapshot and requested budget, not a fabricated READY fact."""
    _validate_request(policy, budget)
    return _preflight(build_cider_preview(snapshot), policy, budget)


class ValidatedAcquisitionUnavailable(RuntimeError):
    """A diagnostic adapter cannot authorize validated execution."""

    def __init__(self, report: CompatibilityReport):
        self.report = report
        super().__init__("Validated acquisition unavailable; inspect the preflight report.")


def execute_validated_baseline(snapshot: RetrievalSnapshot, *, policy: str, budget: int) -> None:
    """Fail closed until a separately validated and authorized provider exists.

    This is intentionally not a mode flag on the diagnostic ranking function.
    Even a future READY report alone cannot grant permission to execute.
    """
    raise ValidatedAcquisitionUnavailable(baseline_preflight(snapshot, policy=policy, budget=budget))


@dataclass(frozen=True, slots=True)
class RankedObject:
    rank: int
    identity: AlertIdentity
    candidate_index: int
    score: float
    raw_predicted_class: str
    raw_max_probability: float
    label_status: str
    latest_observed: AlertIdentity | None


@dataclass(frozen=True, slots=True)
class DiagnosticRanking:
    retrieval_snapshot_id: str
    candidate_preview_id: str
    population: str
    candidate_count: int
    policy: str
    budget: int
    seed: int | None
    preflight: CompatibilityReport
    selected: tuple[RankedObject, ...]
    numpy_version: str

    def _body(self) -> dict:
        return {
            "schema_version": 1,
            "kind": "boom_cider_diagnostic_ranking",
            "validated_acquisition": False,
            "model_provenance": "unverified",
            "survey": "ZTF",
            "model": "cider_mid",
            "model_version": "prod8_mid",
            "taxonomy": "cider_8class_v1",
            "class_names": CIDER_CLASS_NAMES,
            "probability_convention": "raw" if self.policy != "random" else None,
            "score_convention": {"random": "uniform_[0,1)", "entropy": "entropy_nats",
                                 "margin": "negative_top_two_gap"}[self.policy],
            "rng": "PCG64" if self.policy == "random" else None,
            "ordering": "object_id_ascending_stable_ties",
            "execution": "ActiveLearningLoop.query",
            **asdict(self),
        }

    @property
    def result_id(self) -> str:
        return hashlib.sha256(_canonical(self._body()).encode()).hexdigest()

    def to_dict(self) -> dict:
        return {**self._body(), "result_id": self.result_id}

    def save(self, path: str | Path) -> None:
        """Write a new private local result, never overwriting an existing one."""
        data = _canonical(self.to_dict()) + "\n"
        path = Path(path)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(data)
        except BaseException:
            path.unlink(missing_ok=True)
            raise


def _canonical(value: dict) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def rank_cider_diagnostic(snapshot: RetrievalSnapshot, *, policy: str, budget: int,
                          seed: int | None = None) -> DiagnosticRanking:
    """Rank the same frozen diagnostic population without mutating state.

    The temporary Pool's unlabeled_ids means selection eligibility only. The
    actual astronomical label status remains unknown. No broker call, oracle,
    training, follow-up or campaign transition is performed.
    """
    _validate_ranking_request(policy, budget, seed)

    preview = build_cider_preview(snapshot)
    return _rank_prepared_cider_diagnostic(
        snapshot, preview, policy=policy, budget=budget, seed=seed,
    )


def _rank_prepared_cider_diagnostic(
    snapshot: RetrievalSnapshot, preview: CiderCandidatePreview, *,
    policy: str, budget: int, seed: int | None = None,
    timings: dict[str, float] | None = None,
) -> DiagnosticRanking:
    """Rank a preview prepared by the trusted diagnostic adapter, once per run."""
    started = perf_counter()
    _validate_ranking_request(policy, budget, seed)
    candidates = preview.candidates
    count = len(candidates)
    if budget > count:
        raise ValueError(f"Requested {budget} objects but only {count} diagnostic candidates exist.")
    ids = [c.prediction.identity.object_id for c in candidates]
    if ids != sorted(set(ids)):
        raise ValueError("Diagnostic candidate identities must be unique and canonically ordered.")
    report = _preflight(preview, policy, budget)
    pool = Pool(unlabeled_ids=ids)
    if policy == "random":
        scorer = RandomScorer(np.random.Generator(np.random.PCG64(seed)))
        data = count
    else:
        scorer = EntropyScorer() if policy == "entropy" else MarginScorer()
        values = np.asarray([c.prediction.raw_probabilities for c in candidates], dtype=float)
        if values.shape != (count, len(CIDER_CLASS_NAMES)):
            raise ValueError("Raw probability rows do not align with the candidate taxonomy.")
        data = ClassificationPredictions(values=values, output_type="probabilities")
        data.as_probabilities()
    loop = ActiveLearningLoop(scorer=scorer, selector=TopKSelector(), pool=pool)
    if timings is not None:
        timings["ranking_preparation"] = perf_counter() - started
    started = perf_counter()
    selection = loop.query(ids=ids, acquisition_data=data, k=budget)
    if timings is not None:
        # The core query currently combines scoring and selection.
        timings["scoring_and_selection"] = perf_counter() - started
    started = perf_counter()
    if (len(selection) != budget or len(set(selection.ids)) != budget
            or not np.all(np.isfinite(selection.scores))):
        raise RuntimeError("Invalid baseline selection output.")
    if (pool.unlabeled_ids != frozenset(ids) or pool.pending_ids
            or pool.labeled_ids or pool.excluded_ids):
        raise RuntimeError("Read-only ranking unexpectedly changed the temporary pool.")
    rows = []
    for rank, (obj, index, score) in enumerate(
        zip(selection.ids, selection.indices, selection.scores, strict=True), start=1,
    ):
        i = int(index)
        if not 0 <= i < count or ids[i] != obj:
            raise RuntimeError("Selection indices do not align with candidate identities.")
        c = candidates[i]
        raw = c.prediction.raw_probabilities
        top = int(np.argmax(raw))
        rows.append(RankedObject(rank, c.prediction.identity, i, float(score),
                                 CIDER_CLASS_NAMES[top], raw[top], c.label_status,
                                 c.latest_observed))
    result = DiagnosticRanking(snapshot.snapshot_id, preview.snapshot_id, snapshot.population,
                               count, policy, budget, seed, report, tuple(rows), np.__version__)
    if timings is not None:
        timings["ranking_result_assembly"] = perf_counter() - started
    return result
