"""Offline broker ranking tests using the existing numerical core."""
from dataclasses import replace
import hashlib
import json

import numpy as np
import pytest

from al_pipeline.astronomy.boom.baseline_acquisition import (
    baseline_policy_registry, baseline_preflight, execute_validated_baseline,
    rank_cider_diagnostic, ValidatedAcquisitionUnavailable,
)
from al_pipeline.astronomy.boom.capabilities import CIDER_CLASS_NAMES
from al_pipeline.astronomy.boom.cider_products import build_cider_preview
from al_pipeline.astronomy.boom.retrieval import (
    AlertIdentity, CIDER_ALPHA_PRESENT, RetrievedAlert, RetrievalConfig, RetrievalSnapshot,
)
from al_pipeline.core.capabilities import (
    CompatibilityStatus, DEFAULT_POLICY_REGISTRY, ImplementationStatus, IssueReason,
)
from al_pipeline.core.loop import ActiveLearningLoop

JD = 2461374.7991204


def row(candid, obj, alpha, jd=JD):
    identity = AlertIdentity(candid, obj, jd, 1, JD+1, 9)
    products = {} if alpha is None else {"applecider_outputs": {
        "model": "cider_mid", "model_version": "prod8_mid",
        "taxonomy_version": "cider_8class_v1", "alpha": dict(zip(CIDER_CLASS_NAMES, alpha)),
        "modalities_used": {"photometry": True, "metadata": True,
                            "science_stamp": True, "reference_stamp": True, "redshift": False},
        "n_detections_used": 2, "horizon_days": 100.0,
    }, "applecider_fusion": {"class_probabilities": dict.fromkeys(CIDER_CLASS_NAMES, 0.125),
                              "abstain_completely": True}}
    return RetrievedAlert(identity, json.dumps(products, sort_keys=True))


def snapshot(*rows):
    return RetrievalSnapshot(RetrievalConfig(JD-1, JD+1), "https://example.test/api",
                             ("applecider_fusion", "applecider_outputs"), "start", "end",
                             2, 1, 0, tuple(sorted(rows, key=lambda r: r.identity.candid)))


@pytest.fixture
def frozen():
    return snapshot(row(1, "C", [31]+[1]*7), row(2, "B", [10,10]+[1]*6),
                    row(3, "A", [1]*8), row(4, "A", None, JD+0.5),
                    row(5, "D", [1]*8), row(6, "E", None))


def ids(result):
    return [r.identity.object_id for r in result.selected]


@pytest.mark.parametrize("policy", ["entropy", "margin"])
def test_uncertainty_uses_raw_and_stable_ties(frozen, policy):
    result = rank_cider_diagnostic(frozen, policy=policy, budget=4)
    assert ids(result) == (["A", "D", "B", "C"] if policy == "entropy"
                           else ["A", "B", "D", "C"])
    if policy == "entropy":
        assert result.selected[0].score == pytest.approx(np.log(8))
        assert result.selected[-1].score == pytest.approx(-sum(
            p*np.log(p) for p in [31/38]+[1/38]*7))
    else:
        assert result.selected[0].score == 0
        assert result.selected[-1].score == pytest.approx(-30/38)
    assert result.selected[0].identity.candid == 3
    assert result.selected[0].latest_observed.candid == 4
    assert all(r.label_status == "unknown" for r in result.selected)
    assert result.candidate_count == 4
    assert result.selected[0].raw_predicted_class == CIDER_CLASS_NAMES[0]


def test_random_reproducible_and_matches_generator(frozen):
    a = rank_cider_diagnostic(frozen, policy="random", budget=4, seed=135)
    b = rank_cider_diagnostic(frozen, policy="random", budget=4, seed=135)
    assert a.result_id == b.result_id
    scores = np.random.Generator(np.random.PCG64(135)).random(4)
    order = np.argsort(-scores, kind="stable")
    assert ids(a) == ["ABCD"[i] for i in order]
    assert [r.score for r in a.selected] == pytest.approx(scores[order])
    assert a.to_dict()["probability_convention"] is None


@pytest.mark.parametrize("policy,seed", [("random", 135), ("entropy", None), ("margin", None)])
def test_budget_prefix_and_shared_snapshot(frozen, policy, seed):
    full = rank_cider_diagnostic(frozen, policy=policy, budget=4, seed=seed)
    small = rank_cider_diagnostic(frozen, policy=policy, budget=2, seed=seed)
    assert full.selected[:2] == small.selected
    assert full.candidate_preview_id == build_cider_preview(frozen).snapshot_id
    assert full.retrieval_snapshot_id == frozen.snapshot_id
    assert full.result_id != small.result_id
    assert [r.rank for r in full.selected] == [1,2,3,4]


@pytest.mark.parametrize("budget", [0, -1, 5, True, 1.5])
def test_invalid_budget(frozen, budget):
    with pytest.raises(ValueError):
        rank_cider_diagnostic(frozen, policy="entropy", budget=budget)


@pytest.mark.parametrize("seed", [None, -1, True, 1.5])
def test_invalid_random_seed(frozen, seed):
    with pytest.raises(ValueError):
        rank_cider_diagnostic(frozen, policy="random", budget=1, seed=seed)


def test_unknown_policy_and_irrelevant_seed(frozen):
    with pytest.raises(ValueError):
        rank_cider_diagnostic(frozen, policy="bald", budget=1)
    with pytest.raises(ValueError):
        rank_cider_diagnostic(frozen, policy="entropy", budget=1, seed=135)


def test_empty_population():
    with pytest.raises(ValueError):
        rank_cider_diagnostic(snapshot(), policy="random", budget=1, seed=135)


def test_no_committed_acquisition(frozen, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Committed acquisition must not be called")
    monkeypatch.setattr(ActiveLearningLoop, "acquire", forbidden)
    before = frozen.snapshot_id
    rank_cider_diagnostic(frozen, policy="random", budget=2, seed=135)
    assert frozen.snapshot_id == before


@pytest.mark.parametrize("policy", ["random", "entropy", "margin"])
def test_registry_and_validated_gate(frozen, policy):
    registry = baseline_policy_registry()
    assert registry.get_policy(policy).implementation == ImplementationStatus.IMPLEMENTED
    assert registry.get_policy("bald").implementation == ImplementationStatus.PLANNED
    assert DEFAULT_POLICY_REGISTRY.get_policy(policy).implementation == ImplementationStatus.PLANNED
    report = baseline_preflight(frozen, policy=policy, budget=2)
    assert report.status == CompatibilityStatus.BLOCKED
    assert IssueReason.UNKNOWN_PROVENANCE in {i.reason for i in report.issues}
    assert IssueReason.POLICY_NOT_VALIDATED in {i.reason for i in report.issues}
    with pytest.raises(ValidatedAcquisitionUnavailable) as exc:
        execute_validated_baseline(frozen, policy=policy, budget=2)
    assert exc.value.report == report


def test_persist_result(frozen, tmp_path):
    result = rank_cider_diagnostic(frozen, policy="margin", budget=2)
    path = tmp_path / "result.json"
    result.save(path)
    data = json.loads(path.read_text())
    digest = data.pop("result_id")
    assert digest == result.result_id == hashlib.sha256(json.dumps(
        data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    assert data["validated_acquisition"] is False
    assert data["model_provenance"] == "unverified"
    assert data["preflight"]["status"] == "blocked"
    with pytest.raises(FileExistsError):
        result.save(path)


@pytest.mark.parametrize("policy,seed", [("random", 135), ("entropy", None), ("margin", None)])
def test_full_and_targeted_rankings_agree(frozen, policy, seed):
    targeted = replace(frozen, population=CIDER_ALPHA_PRESENT, alerts=tuple(
        a for a in frozen.alerts if "applecider_outputs" in a.products
    ))
    full = rank_cider_diagnostic(frozen, policy=policy, budget=4, seed=seed)
    restricted = rank_cider_diagnostic(targeted, policy=policy, budget=4, seed=seed)
    assert [(r.identity, r.score) for r in full.selected] == [
        (r.identity, r.score) for r in restricted.selected
    ]
    assert full.candidate_preview_id != restricted.candidate_preview_id
    assert all(r.latest_observed is None for r in restricted.selected)


def test_preflight_rejects_oversized_budget(frozen):
    report = baseline_preflight(frozen, policy="entropy", budget=5)
    assert IssueReason.INSUFFICIENT_CANDIDATES in {i.reason for i in report.issues}
