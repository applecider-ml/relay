"""Frozen two-read evidence and diagnostic execution, with synthetic products only."""
from dataclasses import replace
import json

import pytest

from al_pipeline.astronomy.boom.baseline_acquisition import rank_cider_diagnostic
from al_pipeline.astronomy.boom.capabilities import CIDER_CLASS_NAMES
from al_pipeline.astronomy.boom.execution import (
    ExecutionError, FrozenFreshnessProvider, FrozenSnapshotProvider, reconcile_freshness, run_acquisition,
)
from al_pipeline.astronomy.boom.execution_contract import AcquisitionRequest, ExecutionLimits, canonical_json
from al_pipeline.astronomy.boom.freshness import FreshnessRead, ObservationLookup
from al_pipeline.astronomy.boom.retrieval import (
    ALL_OBSERVED, CIDER_ALPHA_PRESENT, AlertIdentity, RetrievalConfig, RetrievalSnapshot, RetrievedAlert,
)
from al_pipeline.core.capabilities import CompatibilityStatus

JD = 2461374.5
LIMITS = ExecutionLimits(3, 100, 50, 10)
URL = "https://example.test/api"
FIELDS = ("applecider_fusion", "applecider_outputs")


def row(candid, obj, jd, *, alpha=True, high=False):
    identity = AlertIdentity(candid, obj, jd, 1, JD+2, 9)
    products = {} if not alpha else {"applecider_outputs": {
        "model": "cider_mid", "model_version": "prod8_mid", "taxonomy_version": "cider_8class_v1",
        "alpha": dict(zip(CIDER_CLASS_NAMES, [30 if high else 1] + [1]*7)),
        "modalities_used": {"photometry": True, "metadata": True,
                            "science_stamp": True, "reference_stamp": True, "redshift": False},
        "n_detections_used": 2, "horizon_days": 100.0,
    }, "applecider_fusion": {"class_probabilities": dict.fromkeys(CIDER_CLASS_NAMES, .125)}}
    return RetrievedAlert(identity, canonical_json(products))


def rows():
    return (row(1, "A", JD+.25), row(2, "A", JD+.5, alpha=False),
            row(3, "B", JD+.25, high=True), row(4, "C", JD+.75),
            row(5, "D", JD+.75, alpha=False), row(6, "C", JD+1, alpha=False))


def req(population=CIDER_ALPHA_PRESENT, *, budget=2, policy="entropy", seed=None,
        scope="historical", cutoff=JD+1, **requirements):
    return AcquisitionRequest("ZTF", "cider_mid", "prod8_mid", "cider_8class_v1", JD, JD+1,
                              population, policy, budget, seed, freshness_requirements_json=canonical_json({
                                  "scope": scope, "evaluation_jd": cutoff, **requirements,
                              }))


def read(request, all_rows=None, *, tag="one"):
    if all_rows is None:
        all_rows = rows()
    eligible = tuple(a for a in all_rows if request.start_jd <= a.identity.jd < request.end_jd
                     and (request.population == ALL_OBSERVED or "applecider_outputs" in a.products))
    snapshot = RetrievalSnapshot(RetrievalConfig(request.start_jd, request.end_jd), URL, FIELDS,
                                 tag+"-start", tag+"-end", 2, 1, 0, eligible, request.population)
    objects = tuple(sorted({a.identity.object_id for a in eligible}))
    cutoff = request.to_dict()["freshness_requirements"]["evaluation_jd"]
    observed = tuple(a.identity for a in all_rows if a.identity.object_id in objects
                     and request.start_jd <= a.identity.jd < cutoff)
    return FreshnessRead(snapshot, ObservationLookup(URL, request.start_jd, cutoff, objects, observed,
                                                   1 if objects else 0, tag+"-obs-start", tag+"-obs-end"))


def pair(request, all_rows=None):
    return FrozenFreshnessProvider(read(request, all_rows, tag="first"), read(request, all_rows, tag="second"))


def run(request, provider):
    return run_acquisition(request, provider=provider, limits=LIMITS)


@pytest.mark.parametrize("population", [ALL_OBSERVED, CIDER_ALPHA_PRESENT])
@pytest.mark.parametrize("policy,seed", [("entropy", None), ("margin", None), ("random", 135)])
def test_freshness_is_eligibility_not_a_score(population, policy, seed):
    request = req(population, policy=policy, seed=seed, max_prediction_lag_days=.125)
    provider = pair(request)
    result = run(request, provider)
    records = {row.object_id: row for row in result.freshness.rows}
    assert records["A"].prediction.candid == 1
    assert records["A"].latest_observation.candid == 2
    assert records["A"].prediction_lag_days == .25
    assert records["A"].exclusion_reasons == ("prediction_lag_exceeded",)
    assert records["C"].latest_observation.candid == 4  # exclusive end
    assert {r.identity.object_id for r in result.ranking.selected} == {"B", "C"}
    assert result.ranking.candidate_count == 2
    if policy != "random":
        baseline = rank_cider_diagnostic(provider.accepted.snapshot, policy=policy, budget=3)
        scores = {r.identity.object_id: r.score for r in baseline.selected}
        assert all(r.score == scores[r.identity.object_id] for r in result.ranking.selected)
    assert result.ranking.preflight.status == CompatibilityStatus.BLOCKED
    assert result.to_dict()["validated_acquisition"] is False
    assert result.to_dict()["schema_version"] == 2
    assert result.to_dict()["freshness_status"] == "assessed_nontransactional"
    assert result.to_dict()["population_counts"]["freshness_excluded_objects"] == 1
    assert result.freshness.to_dict()["historical_availability_verified"] is False
    assert result.freshness.to_dict()["product_revision_provenance"] == "unverified"
    assert all(r.label_status == "unknown" for r in result.ranking.selected)


def test_permitted_lag_falls_back_to_original_observation():
    request = req(budget=3, max_prediction_lag_days=.25)
    result = run(request, pair(request))
    a = next(r for r in result.ranking.selected if r.identity.object_id == "A")
    assert a.identity.candid == 1
    assert result.ranking.candidate_count == 3
    assert result.freshness.rows[0].exclusion_reasons == ()
    assert a.latest_observed is None  # original targeted ranking semantics remain intact


def test_operational_lookup_does_not_replace_with_prediction_outside_window():
    request = req(scope="operational", cutoff=JD+1.5, max_prediction_lag_days=.25, budget=3)
    all_rows = rows()[:-1] + (row(6, "C", JD+1),)
    result = run(request, pair(request, all_rows))
    c = next(r for r in result.ranking.selected if r.identity.object_id == "C")
    assert c.identity.candid == 4
    assert result.freshness.rows[-1].latest_observation.candid == 6
    assert result.freshness.rows[-1].prediction_lag_days == .25


def test_equal_jd_distinct_candid_strict_latest():
    all_rows = (row(1, "A", JD+.5), row(2, "A", JD+.5, alpha=False), row(3, "B", JD+.75))
    request = req(budget=1, require_latest_observation=True, max_prediction_lag_days=0)
    result = run(request, pair(request, all_rows))
    a = result.freshness.rows[0]
    assert a.prediction_lag_days == 0 and not a.latest_match
    assert a.exclusion_reasons == ("not_latest_observation",)
    assert result.ranking.selected[0].identity.object_id == "B"


def test_no_budget_clipping_after_freshness_filter():
    request = req(budget=3, require_latest_observation=True)
    with pytest.raises(ExecutionError) as err:
        run(request, pair(request))
    assert err.value.code == "insufficient_candidates"
    assert err.value.freshness.to_dict()["eligible_candidate_count"] == 2
    assert err.value.report is not None


def test_unknown_freshness_is_not_accepted():
    request = req()
    with pytest.raises(ExecutionError) as err:
        run(request, FrozenSnapshotProvider(read(request).snapshot))
    assert err.value.code == "freshness_unknown"


def test_same_read_is_not_two_reads():
    request = req()
    a = read(request)
    with pytest.raises(ExecutionError) as err:
        run(request, FrozenFreshnessProvider(a, a))
    assert err.value.code == "invalid_freshness_evidence"


@pytest.mark.parametrize("kind", ["content", "new_prediction", "new_nonprediction", "older_nonprediction", "metadata"])
def test_changed_reads_reconciled_once(kind):
    request = req(budget=2)
    old = rows()
    if kind == "content":
        new = (row(1, "A", JD+.25, high=True),) + old[1:]
        assert new[0].identity == old[0].identity
    elif kind == "new_prediction":
        new = old + (row(7, "NEW", JD+.875),)
    elif kind == "new_nonprediction":
        new = old + (row(7, "B", JD+.875, alpha=False),)
    elif kind == "older_nonprediction":
        new = old + (row(7, "A", JD+.125, alpha=False),)
    else:
        new = (replace(old[0], identity=replace(old[0].identity, updated_at=JD+3)),) + old[1:]
    values = iter([read(request, old, tag="1"), read(request, new, tag="2"),
                   read(request, new, tag="3"), read(request, new, tag="4")])
    calls = []
    def collect():
        calls.append(1)
        return next(values)
    provider = reconcile_freshness(request, read=collect, limits=LIMITS)
    assert len(calls) == 4 and len(provider.rejected_pair_ids) == 1
    assert provider.accepted.snapshot.started_at == "4-start"
    assert run(request, provider).freshness.rejected_pair_ids == provider.rejected_pair_ids


def test_delayed_enrichment_updates_representative_in_new_frozen_pair():
    request = req(budget=3, max_prediction_lag_days=.25)
    initial = pair(request)
    result = run(request, initial)
    new = rows()[:1] + (row(2, "A", JD+.5),) + rows()[2:]
    later = run(request, pair(request, new))
    assert later.freshness.rows[0].prediction.candid == 2
    assert result.freshness.rows[0].prediction.candid == 1
    assert run(request, initial).scientific_id == result.scientific_id


def test_persistent_mismatch_fails_without_fifth_read():
    request = req()
    new = (row(1, "A", JD+.25, high=True),) + rows()[1:]
    values = iter([read(request, rows(), tag="1"), read(request, new, tag="2"),
                   read(request, rows(), tag="3"), read(request, new, tag="4")])
    calls = []
    def collect():
        calls.append(1)
        return next(values)
    with pytest.raises(ExecutionError) as err:
        reconcile_freshness(request, read=collect, limits=LIMITS)
    assert err.value.code == "freshness_inconsistent" and len(calls) == 4


@pytest.mark.parametrize("kind,code", [
    ("missing", "freshness_inconsistent"), ("wrong_scope", "invalid_freshness_evidence"),
    ("wrong_broker", "invalid_freshness_evidence"), ("unexpected_object", "invalid_freshness_evidence"),
    ("outside", "invalid_freshness_evidence"), ("wrong_program", "invalid_freshness_evidence"),
    ("duplicate", "invalid_freshness_evidence"), ("over_limit", "invalid_freshness_evidence"),
    ("changed_identity", "freshness_inconsistent"),
])
def test_bad_lookup_evidence(kind, code):
    request = req()
    provider = pair(request)
    lookup = provider.accepted.observations
    identities = lookup.identities
    if kind == "missing":
        lookup = replace(lookup, identities=identities[1:])
    elif kind == "wrong_scope":
        lookup = replace(lookup, end_jd=JD+2)
    elif kind == "wrong_broker":
        lookup = replace(lookup, broker_url="https://other.test/api")
    elif kind == "unexpected_object":
        lookup = replace(lookup, identities=identities + (row(9, "X", JD+.5).identity,))
    elif kind == "outside":
        lookup = replace(lookup, identities=identities + (row(9, "A", JD+1).identity,))
    elif kind == "wrong_program":
        lookup = replace(lookup, identities=(replace(identities[0], program_id=2),)+identities[1:])
    elif kind == "duplicate":
        lookup = replace(lookup, identities=(identities[0],)+identities)
    elif kind == "over_limit":
        lookup = replace(lookup, identities=identities+tuple(row(i, "A", JD+.5).identity for i in range(10, 111)))
    elif kind == "changed_identity":
        lookup = replace(lookup, identities=(replace(identities[0], updated_at=JD+3),)+identities[1:])
    with pytest.raises(ExecutionError) as err:
        run(request, replace(provider, accepted=replace(provider.accepted, observations=lookup)))
    assert err.value.code == code


def test_full_population_detects_new_in_window_nonprediction():
    request = req(ALL_OBSERVED)
    provider = pair(request)
    lookup = provider.accepted.observations
    lookup = replace(lookup, identities=lookup.identities + (row(7, "A", JD+.125, alpha=False).identity,))
    with pytest.raises(ExecutionError) as err:
        run(request, replace(provider, accepted=replace(provider.accepted, observations=lookup)))
    assert err.value.code == "freshness_inconsistent"


def test_validated_request_and_lookup_limit_rejected_before_io():
    calls = []
    def forbidden():
        calls.append(1)
        pytest.fail("No broker read is permitted")
    with pytest.raises(ExecutionError) as err:
        reconcile_freshness(replace(req(), execution_mode="validated"), read=forbidden, limits=LIMITS)
    assert err.value.code == "validated_unavailable"
    with pytest.raises(ExecutionError) as err:
        reconcile_freshness(req(scope="operational", cutoff=JD+4), read=forbidden, limits=LIMITS)
    assert err.value.code == "window_limit" and not calls


def test_provider_error_is_terminal():
    calls = []
    def fail():
        calls.append(1)
        raise TimeoutError("private error details")
    with pytest.raises(ExecutionError) as err:
        reconcile_freshness(req(), read=fail, limits=LIMITS)
    assert err.value.code == "freshness_provider_failed" and len(calls) == 1
    assert "private" not in str(err.value)


def test_bundle_roundtrip_preserves_science_and_private_files(tmp_path):
    request = req(budget=3)
    provider = pair(request)
    directory = tmp_path / "bundle"
    provider.save(directory)
    loaded = FrozenFreshnessProvider.load(directory)
    assert loaded == provider
    assert run(request, loaded).scientific_id == run(request, provider).scientific_id
    assert directory.stat().st_mode & 0o077 == 0
    assert all(p.stat().st_mode & 0o077 == 0 for p in directory.iterdir())
    with pytest.raises(FileExistsError):
        provider.save(directory)
    path = directory / "manifest.json"
    data = json.loads(path.read_text())
    data["accepted_lookup"]["end_jd"] += 1
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="fingerprint"):
        FrozenFreshnessProvider.load(directory)
