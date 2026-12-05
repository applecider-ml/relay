"""Fixture-only tests of the common execution boundary and existing baseline."""
from dataclasses import replace
import json
import math

import pytest

from al_pipeline.astronomy.boom import execution
from al_pipeline.astronomy.boom.baseline_acquisition import (
    execute_validated_baseline, rank_cider_diagnostic, ValidatedAcquisitionUnavailable,
)
from al_pipeline.astronomy.boom.capabilities import CIDER_CLASS_NAMES
from al_pipeline.astronomy.boom.execution import (
    ExecutionError, FrozenSnapshotProvider, run_acquisition,
)
from al_pipeline.astronomy.boom.execution_contract import (
    AcquisitionRequest, AttemptIdentity, ExecutionLimits, fingerprint,
)
from al_pipeline.astronomy.boom.retrieval import (
    ALL_OBSERVED, CIDER_ALPHA_PRESENT, AlertIdentity, RetrievedAlert,
    RetrievalConfig, RetrievalSnapshot,
)
from al_pipeline.core.capabilities import CompatibilityStatus
from al_pipeline.core.loop import ActiveLearningLoop

JD = 2461374.7991204
LIMITS = ExecutionLimits(3, 100, 50, 10)


def row(candid, obj, alpha, jd=JD):
    identity = AlertIdentity(candid, obj, jd, 1, JD + 1, 9)
    products = {} if alpha is None else {"applecider_outputs": {
        "model": "cider_mid", "model_version": "prod8_mid",
        "taxonomy_version": "cider_8class_v1", "alpha": dict(zip(CIDER_CLASS_NAMES, alpha)),
        "modalities_used": {"photometry": True, "metadata": True,
                            "science_stamp": True, "reference_stamp": True, "redshift": False},
        "n_detections_used": 2, "horizon_days": 100.0,
    }, "applecider_fusion": {"class_probabilities": dict.fromkeys(CIDER_CLASS_NAMES, 0.125),
                              "abstain_completely": True}}
    return RetrievedAlert(identity, json.dumps(products, sort_keys=True))


@pytest.fixture
def frozen():
    rows = (row(1, "C", [31] + [1]*7), row(2, "B", [10, 10] + [1]*6),
            row(3, "A", [1]*8), row(4, "A", None, JD + 0.5),
            row(5, "D", [1]*8), row(6, "E", None))
    return RetrievalSnapshot(RetrievalConfig(JD-1, JD+1), "https://example.test/api",
                             ("applecider_fusion", "applecider_outputs"), "start", "end",
                             2, 1, 0, rows)


def request(snapshot, policy="entropy", seed=None, budget=2):
    return AcquisitionRequest("ZTF", "cider_mid", "prod8_mid", "cider_8class_v1",
                              snapshot.config.start_jd, snapshot.config.end_jd,
                              snapshot.population, policy, budget, seed)


class SpyProvider:
    def __init__(self, snapshot):
        self.snapshot = snapshot
        self.requests = []

    def get_snapshot(self, req):
        self.requests.append(req)
        return self.snapshot


@pytest.mark.parametrize("policy,seed", [("entropy", None), ("margin", None), ("random", 135)])
def test_matches_baseline_and_is_reproducible(frozen, policy, seed, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("No campaign acquisition or mutation is allowed")
    monkeypatch.setattr(ActiveLearningLoop, "acquire", forbidden)
    req = request(frozen, policy, seed, 4)
    provider = SpyProvider(frozen)
    before = frozen.snapshot_id
    first = run_acquisition(req, provider=provider, limits=LIMITS,
                            attempt=AttemptIdentity("r1", "a1"))
    second = run_acquisition(req, provider=provider, limits=LIMITS,
                             attempt=AttemptIdentity("r1", "a2"))
    baseline = rank_cider_diagnostic(frozen, policy=policy, budget=4, seed=seed)
    assert first.ranking == baseline == second.ranking
    assert first.scientific_id == second.scientific_id
    assert first.to_dict()["artifact_id"] != second.to_dict()["artifact_id"]
    assert frozen.snapshot_id == before
    assert provider.requests == [req, req]
    assert len({r.identity.object_id for r in first.ranking.selected}) == 4
    assert all(r.label_status == "unknown" for r in first.ranking.selected)
    assert first.ranking.preflight.status == CompatibilityStatus.BLOCKED
    assert first.to_dict()["validated_acquisition"] is False
    assert first.to_dict()["freshness_status"] == "unassessed"
    assert first.to_dict()["population_counts"] == {
        "alerts": 6, "objects_in_retrieval_scope": 5, "diagnostic_candidates": 4,
        "excluded_objects": 1, "requested_budget": 4, "returned": 4,
    }
    assert dict(first.alert_issue_counts) == {"missing_alpha": 2}
    assert first.ranking.selected[0].rank == 1
    assert set(dict(first.stage_seconds)) == {
        "request_validation", "snapshot_provider", "snapshot_validation",
        "candidate_preparation", "ranking_preparation", "scoring_and_selection",
        "ranking_result_assembly", "result_validation",
    }
    assert all(math.isfinite(t) and t >= 0 for _, t in first.stage_seconds)
    assert sum(t for _, t in first.stage_seconds) <= first.elapsed_seconds


@pytest.mark.parametrize("updates,code", [
    ({"execution_mode": "validated"}, "validated_unavailable"),
    ({"survey": "Rubin"}, "unsupported_model"), ({"model_id": "other"}, "unsupported_model"),
    ({"model_version": "other"}, "unsupported_model"),
    ({"taxonomy_id": "other"}, "unsupported_model"),
    ({"population": "all_archive"}, "unsupported_population"),
    ({"policy": "unknown"}, "unknown_policy"), ({"seed": 135}, "invalid_seed"),
    ({"policy": "random"}, "invalid_seed"), ({"budget": 11}, "budget_limit"),
    ({"end_jd": JD+4}, "window_limit"), ({"campaign_id": "test"}, "context_unavailable"),
    ({"programme_id": "p", "programme_config_version": "1"}, "context_unavailable"),
    ({"filters_json": '{"drb":0.5}'}, "unsupported_configuration"),
    ({"policy_parameters_json": '{"temperature":2}'}, "unsupported_configuration"),
    ({"freshness_requirements_json": '{"max_age":1}'}, "unsupported_configuration"),
])
def test_rejects_before_provider_access(frozen, updates, code):
    spy = SpyProvider(frozen)
    with pytest.raises(ExecutionError) as err:
        run_acquisition(replace(request(frozen), **updates), provider=spy, limits=LIMITS)
    assert err.value.code == code
    assert not spy.requests


def test_original_validated_gate_stays_closed(frozen):
    with pytest.raises(ValidatedAcquisitionUnavailable):
        execute_validated_baseline(frozen, policy="entropy", budget=2)


@pytest.mark.parametrize("policy", ["bald", "fisher_batch", "core_set", "batchbald"])
def test_advanced_policy_returns_registry_rejection(frozen, policy):
    with pytest.raises(ExecutionError) as err:
        run_acquisition(request(frozen, policy), provider=FrozenSnapshotProvider(frozen), limits=LIMITS)
    assert err.value.code == "unsupported_policy"
    assert err.value.report is not None
    assert err.value.report.status != CompatibilityStatus.READY
    assert err.value.report.issues


def test_no_budget_clipping(frozen):
    with pytest.raises(ExecutionError) as err:
        run_acquisition(request(frozen, budget=5), provider=FrozenSnapshotProvider(frozen), limits=LIMITS)
    assert err.value.code == "insufficient_candidates"
    assert err.value.report is not None


@pytest.mark.parametrize("field,value,code", [
    ("max_alerts", 5, "alert_limit"), ("max_candidates", 3, "candidate_limit"),
])
def test_no_population_clipping(frozen, field, value, code):
    with pytest.raises(ExecutionError) as err:
        run_acquisition(request(frozen), provider=FrozenSnapshotProvider(frozen),
                        limits=replace(LIMITS, **{field: value}))
    assert err.value.code == code


@pytest.mark.parametrize("kind,code", [
    ("duplicate", "invalid_snapshot"), ("unordered", "invalid_snapshot"),
    ("end_boundary", "invalid_snapshot"), ("wrong_program", "invalid_snapshot"),
    ("missing_fields", "missing_products"), ("wrong_scope", "scope_mismatch"),
    ("targeted_missing_alpha", "invalid_snapshot"),
])
def test_malformed_snapshot_rejected(frozen, kind, code):
    req = request(frozen)
    rows = frozen.alerts
    if kind == "duplicate":
        other = replace(frozen, alerts=(rows[0],) + rows)
    elif kind == "unordered":
        other = replace(frozen, alerts=tuple(reversed(rows)))
    elif kind == "end_boundary":
        other = replace(frozen, alerts=(replace(rows[0], identity=replace(
            rows[0].identity, jd=req.end_jd)),) + rows[1:])
    elif kind == "wrong_program":
        other = replace(frozen, alerts=(replace(rows[0], identity=replace(
            rows[0].identity, program_id=2)),) + rows[1:])
    elif kind == "missing_fields":
        other = replace(frozen, product_fields=("applecider_fusion",))
    elif kind == "wrong_scope":
        other = replace(frozen, config=replace(frozen.config, end_jd=req.end_jd+1))
    else:
        other = replace(frozen, population=CIDER_ALPHA_PRESENT)
        req = request(other)
    with pytest.raises(ExecutionError) as err:
        run_acquisition(req, provider=SpyProvider(other), limits=LIMITS)
    assert err.value.code == code


def test_targeted_scope_does_not_claim_latest_observation(frozen):
    targeted = replace(frozen, population=CIDER_ALPHA_PRESENT, alerts=tuple(
        a for a in frozen.alerts if "applecider_outputs" in a.products))
    result = run_acquisition(request(targeted, budget=4), provider=FrozenSnapshotProvider(targeted), limits=LIMITS)
    assert targeted.population != ALL_OBSERVED
    assert all(r.latest_observed is None for r in result.ranking.selected)
    assert result.to_dict()["freshness_status"] == "unassessed"


@pytest.mark.parametrize("kind", ["duplicate", "identity", "nan", "count", "snapshot", "order"])
def test_invalid_ranking_is_not_accepted(frozen, kind, monkeypatch):
    original = execution._rank_prepared_cider_diagnostic
    def corrupt(*args, **kwargs):
        result = original(*args, **kwargs)
        a, b = result.selected
        if kind == "duplicate":
            return replace(result, selected=(a, replace(a, rank=2)))
        if kind == "identity":
            return replace(result, selected=(replace(a, identity=replace(a.identity, candid=999)), b))
        if kind == "nan":
            return replace(result, selected=(replace(a, score=float("nan")), b))
        if kind == "count":
            return replace(result, candidate_count=result.candidate_count+1)
        if kind == "snapshot":
            return replace(result, candidate_preview_id="wrong")
        return replace(result, selected=(replace(b, rank=1), replace(a, rank=2)))
    monkeypatch.setattr(execution, "_rank_prepared_cider_diagnostic", corrupt)
    with pytest.raises(ExecutionError) as err:
        run_acquisition(request(frozen), provider=FrozenSnapshotProvider(frozen), limits=LIMITS)
    assert err.value.code == "invalid_result"


def test_persist_private_envelope(frozen, tmp_path):
    result = run_acquisition(request(frozen), provider=FrozenSnapshotProvider(frozen), limits=LIMITS)
    path = tmp_path / "result.json"
    result.save(path)
    data = json.loads(path.read_text())
    digest = data.pop("artifact_id")
    assert digest == fingerprint(data)
    assert AcquisitionRequest.from_dict(data["request"]).request_id == data["request_id"]
    assert data["ranking"]["result_id"] == result.ranking.result_id
    assert path.stat().st_mode & 0o077 == 0
    with pytest.raises(FileExistsError):
        result.save(path)
