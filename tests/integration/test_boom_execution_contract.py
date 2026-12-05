"""Scientific request and independent execution limits, without data access."""
from dataclasses import FrozenInstanceError, replace
import json

import pytest

from al_pipeline.astronomy.boom.execution_contract import (
    AcquisitionRequest, AttemptIdentity, ExecutionLimits, canonical_json,
)


def request():
    return AcquisitionRequest("ZTF", "cider_mid", "prod8_mid", "cider_8class_v1",
                              2461374.0, 2461375.0, "all_observed", "entropy", 2)


def test_request_roundtrip_and_fingerprint():
    req = request()
    assert AcquisitionRequest.from_dict(req.to_dict()) == req
    assert AcquisitionRequest.from_json(canonical_json(req.to_dict())) == req
    assert len(req.request_id) == 64
    assert replace(req, budget=3).request_id != req.request_id
    assert replace(req, model_version="different").request_id != req.request_id
    assert replace(req, end_jd=req.end_jd + 1).request_id != req.request_id
    assert replace(req, execution_mode="validated").request_id != req.request_id
    with pytest.raises(FrozenInstanceError):
        req.budget = 10


def test_request_parameters_are_immutable_and_canonical():
    data = request().to_dict()
    data["policy_parameters"] = {"b": [1, 2], "a": 4}
    req = AcquisitionRequest.from_dict(data)
    digest = req.request_id
    data["policy_parameters"]["b"].append(3)
    req.to_dict()["policy_parameters"]["b"].append(4)
    assert req.request_id == digest
    assert req.to_dict()["policy_parameters"] == {"a": 4, "b": [1, 2]}
    assert req == replace(req, policy_parameters_json='{"a":4,"b":[1,2]}')


@pytest.mark.parametrize("updates", [
    {"budget": 0}, {"budget": -1}, {"budget": True}, {"budget": 1.5},
    {"start_jd": float("nan")}, {"end_jd": float("inf")}, {"start_jd": True},
    {"end_jd": 2461374.0}, {"survey": ""}, {"model_id": " a "},
    {"seed": -1}, {"seed": True}, {"seed": 1.5}, {"unit": "alert"},
    {"execution_mode": "commit"}, {"schema_version": 2}, {"schema_version": True},
    {"programme_id": "p"}, {"programme_config_version": "1"},
    {"policy_parameters_json": "[]"}, {"filters_json": '{"x": NaN}'},
    {"freshness_requirements_json": '{"x":1,"x":2}'},
])
def test_bad_request_fields(updates):
    with pytest.raises(ValueError):
        replace(request(), **updates)


@pytest.mark.parametrize("field,value", [
    ("admin", True), ("max_alerts", 100000), ("provider_url", "https://example.test"),
    ("policy_parameters", []), ("filters", {1: 2}),
    ("freshness_requirements", {"x": float("inf")}),
    ("policy_parameters_json", "{}"),
])
def test_wire_does_not_accept_unknown_or_malformed_fields(field, value):
    with pytest.raises(ValueError):
        AcquisitionRequest.from_dict({**request().to_dict(), field: value})


def test_duplicate_wire_fields_rejected():
    body = json.dumps(request().to_dict())
    with pytest.raises(ValueError):
        AcquisitionRequest.from_json(body[:-1] + ', "budget": 1}')


@pytest.mark.parametrize("updates", [
    {"max_window_days": 0}, {"max_window_days": float("inf")},
    {"max_alerts": True}, {"max_candidates": 0}, {"max_budget": 1.5},
])
def test_limits_validated_independently(updates):
    with pytest.raises(ValueError):
        replace(ExecutionLimits(1, 100, 50, 5), **updates)


def test_attempt_identifiers_are_separate_from_request():
    before = request().request_id
    assert AttemptIdentity("run-1", "attempt-1") != AttemptIdentity("run-1", "attempt-2")
    assert request().request_id == before
    with pytest.raises(ValueError):
        AttemptIdentity("run-1", "")
