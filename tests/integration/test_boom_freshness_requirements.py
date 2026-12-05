"""Pure scientific configuration and threshold boundaries."""
from dataclasses import replace

import pytest

from al_pipeline.astronomy.boom.execution_contract import AcquisitionRequest, canonical_json
from al_pipeline.astronomy.boom.freshness import FreshnessRequirements

JD = 2461374.5


def request(**freshness):
    return AcquisitionRequest("ZTF", "cider_mid", "prod8_mid", "cider_8class_v1",
                              JD, JD + 1, "all_observed", "entropy", 1,
                              freshness_requirements_json=canonical_json(freshness))


def test_legacy_request_has_no_requirements():
    assert FreshnessRequirements.from_request(request()) is None


@pytest.mark.parametrize("updates", [
    {"scope": "unknown"}, {"scope": 1}, {"evaluation_jd": JD},
    {"evaluation_jd": JD + 2}, {"evaluation_jd": True}, {"evaluation_jd": None},
    {"max_observation_age_days": -1}, {"max_prediction_age_days": "1"},
    {"max_prediction_lag_days": True}, {"require_latest_observation": 1},
    {"unknown": 1}, {"max_prediction_age_days": []},
])
def test_invalid_freshness_requirements(updates):
    body = {"scope": "historical", "evaluation_jd": JD + 1, **updates}
    with pytest.raises(ValueError):
        FreshnessRequirements.from_request(request(**body))


@pytest.mark.parametrize("missing", ["scope", "evaluation_jd"])
def test_required_fields(missing):
    body = {"scope": "historical", "evaluation_jd": JD + 1}
    del body[missing]
    with pytest.raises(ValueError):
        FreshnessRequirements.from_request(request(**body))


def test_historical_and_operational_scope():
    h = request(scope="historical", evaluation_jd=JD + 1)
    o = request(scope="operational", evaluation_jd=JD + 1.5)
    assert FreshnessRequirements.from_request(h).evaluation_jd == JD + 1
    assert FreshnessRequirements.from_request(o).evaluation_jd == JD + 1.5
    assert h.request_id != o.request_id
    assert AcquisitionRequest.from_dict(o.to_dict()) == o
    with pytest.raises(ValueError):
        FreshnessRequirements.from_request(replace(o, end_jd=JD + 2))


def test_threshold_equality_and_strict_identity():
    r = FreshnessRequirements.from_request(request(
        scope="historical", evaluation_jd=JD+1, max_observation_age_days=.25,
        max_prediction_age_days=.5, max_prediction_lag_days=.25,
        require_latest_observation=True,
    ))
    assert r.reasons(observation_age=.25, prediction_age=.5, lag=.25, latest_match=True) == ()
    assert r.reasons(observation_age=.3, prediction_age=.6, lag=.3, latest_match=False) == (
        "observation_too_old", "prediction_too_old", "prediction_lag_exceeded", "not_latest_observation",
    )


def test_zero_lag_and_same_epoch_distinct_identity():
    r = FreshnessRequirements.from_request(request(
        scope="historical", evaluation_jd=JD+1, max_prediction_lag_days=0,
    ))
    assert r.reasons(observation_age=.5, prediction_age=.5, lag=0, latest_match=False) == ()
    strict = replace(r, require_latest_observation=True)
    assert strict.reasons(observation_age=.5, prediction_age=.5, lag=0, latest_match=False) == (
        "not_latest_observation",
    )
