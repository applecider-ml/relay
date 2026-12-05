"""Bounded observation lookups with a fake BOOM query transport, never live."""
from copy import deepcopy
from dataclasses import replace

import pytest

from al_pipeline.astronomy.boom.execution_contract import AcquisitionRequest, canonical_json
from al_pipeline.astronomy.boom.freshness import (
    FreshnessConflict, FreshnessRequirements, compare_reads, validate_lookup,
)
from al_pipeline.astronomy.boom.freshness_retrieval import BoundedFreshnessReader, collect_latest_observations
from al_pipeline.astronomy.boom.retrieval import CIDER_ALPHA_PRESENT, RetrievalConfig, RetrievalError

JD = 2461374.5
ALPHA = "classifications.applecider_outputs.alpha"


def row(candid, obj, jd, *, alpha=False, program=1):
    value = {"_id": candid, "objectId": obj, "candidate": {"jd": jd, "programid": program},
             "updated_at": JD+2, "enrichment_set": 9}
    if alpha:
        value["classifications"] = {"applecider_outputs": {"alpha": {"dummy": 1}}}
    return value


class FakeQuery:
    base_url = "https://example.test/api"

    def __init__(self, rows):
        self.rows = rows
        self.calls = []

    def post(self, endpoint, payload):
        assert endpoint == "/queries/find"
        assert payload["catalog_name"] == "ZTF_alerts"
        self.calls.append(deepcopy(payload))
        filters = payload["filter"]
        assert filters["candidate.programid"] == 1
        def matches(record):
            if record["candidate"]["programid"] != 1:
                return False
            if "objectId" in filters and record["objectId"] not in filters["objectId"]["$in"]:
                return False
            if "candidate.jd" in filters:
                value = filters["candidate.jd"]
                jd = record["candidate"]["jd"]
                if isinstance(value, dict):
                    if not value["$gte"] <= jd < value["$lt"]:
                        return False
                elif jd != value:
                    return False
            if "_id" in filters:
                value = filters["_id"]
                if "$in" in value and record["_id"] not in value["$in"]:
                    return False
                if "$gt" in value and record["_id"] <= value["$gt"]:
                    return False
            return ALPHA not in filters or "classifications" in record
        result = [deepcopy(r) for r in self.rows if matches(r)]
        if payload.get("sort") == {"_id": 1}:
            result.sort(key=lambda r: r["_id"])
        if not any(k.startswith("classifications.") for k in payload["projection"]):
            for record in result:
                record.pop("classifications", None)
        return {"data": result[:payload["limit"]]}


def request(cutoff=JD+1):
    return AcquisitionRequest("ZTF", "cider_mid", "prod8_mid", "cider_8class_v1", JD, JD+1,
                              CIDER_ALPHA_PRESENT, "entropy", 1, freshness_requirements_json=canonical_json({
                                  "scope": "operational", "evaluation_jd": cutoff,
                              }))


def test_scoped_lookup_ignores_alpha_and_preserves_window_and_public_program():
    client = FakeQuery([
        row(1, "A", JD, alpha=True), row(2, "A", JD+.25), row(3, "A", JD+.25),
        row(4, "B", JD+.5), row(5, "A", JD+1), row(6, "A", JD+.9, program=2),
        row(7, "X", JD+.7),
    ])
    lookup = collect_latest_observations(client, RetrievalConfig(JD, JD+1), ("A", "B"), object_batch_size=1)
    assert tuple(i.candid for i in lookup.identities) == (1, 2, 3, 4)
    assert tuple(i.candid for i in lookup.latest) == (3, 4)
    assert lookup.observed_alert_count == 4
    assert lookup.request_count == 2
    for call in client.calls:
        assert ALPHA not in call["filter"]
        assert not any(key.startswith("classifications") for key in call["projection"])
        assert len(call["filter"]["objectId"]["$in"]) == 1


def test_dense_epoch_exhausts_pages():
    data = [row(i, "A", JD+.0001) for i in range(1, 8)]
    client = FakeQuery(data)
    lookup = collect_latest_observations(client, RetrievalConfig(JD, JD+.0003, page_size=2), ("A",))
    assert lookup.observed_alert_count == 7
    assert lookup.latest[0].candid == 7
    assert any("$gt" in call["filter"].get("_id", {}) for call in client.calls)
    assert all(call["filter"]["objectId"] == {"$in": ["A"]} for call in client.calls)


@pytest.mark.parametrize("limit", ["max_alerts", "max_requests"])
def test_lookup_limits_span_object_chunks(limit):
    client = FakeQuery([row(1, "A", JD+.25), row(2, "B", JD+.5)])
    config = replace(RetrievalConfig(JD, JD+1), **{limit: 1})
    with pytest.raises(RetrievalError):
        collect_latest_observations(client, config, ("A", "B"), object_batch_size=1)


def test_empty_scope_never_queries_whole_catalogue():
    client = FakeQuery([row(1, "A", JD+.25)])
    result = collect_latest_observations(client, RetrievalConfig(JD, JD+1), ())
    assert not client.calls and result.identities == ()


@pytest.mark.parametrize("scope", [("B", "A"), ("A", "A"), ("",)])
def test_invalid_lookup_scope_before_query(scope):
    client = FakeQuery([])
    with pytest.raises(ValueError):
        collect_latest_observations(client, RetrievalConfig(JD, JD+1), scope)
    assert not client.calls


def test_unexpected_object_fails_closed():
    class Bad(FakeQuery):
        def post(self, endpoint, payload):
            return {"data": [row(3, "X", JD+.5)]}
    with pytest.raises(RetrievalError, match="unexpected object"):
        collect_latest_observations(Bad([]), RetrievalConfig(JD, JD+1), ("A",))


def test_reader_retains_independent_primary_and_observation_scopes():
    client = FakeQuery([row(1, "A", JD+.25, alpha=True), row(2, "A", JD+.5),
                        row(3, "A", JD+1), row(4, "B", JD+.25)])
    req = request(JD+1.5)
    reader = BoundedFreshnessReader(client, req, config=RetrievalConfig(JD, JD+1), max_lookup_window_days=2)
    first, second = reader(), reader()
    assert [a.identity.candid for a in first.snapshot.alerts] == [1]
    assert [i.candid for i in first.observations.identities] == [1, 2, 3]
    assert first.observations.latest[0].candid == 3
    assert first.read_id != second.read_id
    requirements = FreshnessRequirements.from_request(req)
    for value in (first, second):
        validate_lookup(req, requirements, value, max_alerts=100)
    compare_reads(first, second)
    assert reader.requests == len(client.calls) == 6 and reader.alerts == 8
    # An older nonprediction arriving after both reads also changes membership.
    client.rows.append(row(5, "A", JD+.125))
    with pytest.raises(FreshnessConflict):
        compare_reads(second, reader())


@pytest.mark.parametrize("limit,cap", [("max_requests", 3), ("max_alerts", 3)])
def test_reader_cumulative_limits_and_terminal_failure(limit, cap):
    client = FakeQuery([row(1, "A", JD+.25, alpha=True), row(2, "A", JD+.5)])
    config = replace(RetrievalConfig(JD, JD+1), **{limit: cap})
    reader = BoundedFreshnessReader(client, request(), config=config, max_lookup_window_days=2)
    assert reader().observations.observed_alert_count == 2
    with pytest.raises(RetrievalError, match="budget exhausted"):
        reader()
    calls = len(client.calls)
    with pytest.raises(RetrievalError):
        reader()
    assert len(client.calls) == calls


def test_over_limit_lookup_scope_before_io():
    client = FakeQuery([])
    with pytest.raises(ValueError):
        BoundedFreshnessReader(client, request(JD+2), config=RetrievalConfig(JD, JD+1), max_lookup_window_days=1)
    assert not client.calls


def test_content_change_detected_without_metadata_change():
    client = FakeQuery([row(1, "A", JD+.25, alpha=True)])
    reader = BoundedFreshnessReader(client, request(), config=RetrievalConfig(JD, JD+1), max_lookup_window_days=2)
    first = reader()
    client.rows[0]["classifications"]["applecider_outputs"]["alpha"]["dummy"] = 2
    second = reader()
    assert first.snapshot.alerts[0].identity == second.snapshot.alerts[0].identity
    with pytest.raises(FreshnessConflict, match="product content changed"):
        compare_reads(first, second)


def test_assessment_retains_exact_prediction_and_latest_identity():
    from types import SimpleNamespace
    from al_pipeline.astronomy.boom.execution_contract import fingerprint
    from al_pipeline.astronomy.boom.freshness import assess_freshness

    client = FakeQuery([row(1, "A", JD+.25, alpha=True), row(2, "A", JD+.5)])
    req = request()
    reader = BoundedFreshnessReader(client, req, config=RetrievalConfig(JD, JD+1), max_lookup_window_days=2)
    first, second = reader(), reader()
    requirements = replace(FreshnessRequirements.from_request(req), max_prediction_lag_days=.125)
    candidate = SimpleNamespace(prediction=SimpleNamespace(identity=second.snapshot.alerts[0].identity))
    preview = SimpleNamespace(candidates=(candidate,))
    report = assess_freshness(requirements, first, second, preview)
    value = report.rows[0]
    assert value.prediction.candid == 1 and value.latest_observation.candid == 2
    assert (value.observation_age_days, value.prediction_age_days, value.prediction_lag_days) == (.5, .75, .25)
    assert value.exclusion_reasons == ("prediction_lag_exceeded",)
    assert value.prediction_content_sha256 == fingerprint(second.snapshot.alerts[0].products)
    assert report.to_dict()["excluded_candidate_count"] == 1
    assert report.to_dict()["eligible_candidate_count"] == 0
    replay = replace(report, rejected_pair_ids=(("a"*64, "b"*64),))
    assert replay.to_dict()["freshness_id"] == report.to_dict()["freshness_id"]
