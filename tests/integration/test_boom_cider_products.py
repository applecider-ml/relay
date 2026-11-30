"""Scientific interpretation of stored products; no live credentials required."""
from dataclasses import replace
import json

import pytest

from al_pipeline.astronomy.boom.capabilities import CIDER_CLASS_NAMES
from al_pipeline.astronomy.boom.cider_products import assess_alert, build_cider_preview
from al_pipeline.astronomy.boom.retrieval import (
    AlertIdentity, CIDER_ALPHA_PRESENT, RetrievedAlert, RetrievalConfig, RetrievalSnapshot,
)
from al_pipeline.core.capabilities import (
    AvailabilityState, CompatibilityStatus, ModelProduct, ProductSource, assess_compatibility,
)

JD = 2461374.7991204


def identity(candid=1, obj="A", jd=JD):
    return AlertIdentity(candid, obj, jd, 1, JD + 1, 9)


def products():
    # Reverse JSON key order deliberately; class order is defined by BOOM.
    alpha = dict(reversed(list(zip(CIDER_CLASS_NAMES, range(1, 9)))))
    return {"applecider_outputs": {
        "model": "cider_mid", "model_version": "prod8_mid", "taxonomy_version": "cider_8class_v1",
        "alpha": alpha, "modalities_used": {"photometry": True, "metadata": True,
            "science_stamp": True, "reference_stamp": True, "redshift": False},
        "n_detections_used": 2, "horizon_days": 100.0,
        "ood": {"is_ood": True},
    }, "applecider_fusion": {
        "class_probabilities": {c: 1 / 8 for c in CIDER_CLASS_NAMES},
        "abstain_completely": True,
    }}


def snap(*rows):
    return RetrievalSnapshot(RetrievalConfig(JD-1, JD+1), "https://example.test/api",
        ("applecider_fusion", "applecider_outputs"), "start", "end", 2, 1, 0,
        tuple(RetrievedAlert(i, json.dumps(p, sort_keys=True)) for i, p in rows))


def test_raw_normalization_and_operational_separation():
    p = assess_alert(identity(), products()).prediction
    assert p.alpha == tuple(range(1, 9))
    assert p.raw_probabilities == pytest.approx(tuple(v/36 for v in range(1, 9)))
    assert p.operational_probabilities == (0.125,) * 8
    assert p.abstain_completely is True
    assert p.operational_issue is None


@pytest.mark.parametrize("field,value,issue", [
    ("model", "wrong", "model_mismatch_or_missing"),
    ("model_version", "wrong", "model_mismatch_or_missing"),
    ("taxonomy_version", "wrong", "taxonomy_mismatch_or_missing"),
    ("alpha", None, "invalid_alpha"),
    ("alpha", {"wrong": 1}, "invalid_alpha"),
    ("modalities_used", {}, "modality_metadata_mismatch_or_missing"),
    ("n_detections_used", 1, "photometry_metadata_mismatch_or_missing"),
    ("n_detections_used", True, "photometry_metadata_mismatch_or_missing"),
    ("horizon_days", 101, "photometry_metadata_mismatch_or_missing"),
])
def test_bad_reported_metadata(field, value, issue):
    p = products()
    p["applecider_outputs"][field] = value
    result = assess_alert(identity(), p)
    assert result.issue == issue and result.prediction is None


@pytest.mark.parametrize("value", [0, -1, float("inf"), float("nan"), True, "1"])
def test_invalid_concentrations(value):
    p = products()
    p["applecider_outputs"]["alpha"][CIDER_CLASS_NAMES[0]] = value
    assert assess_alert(identity(), p).issue == "invalid_alpha"


def test_overflow_is_rejected():
    p = products()
    p["applecider_outputs"]["alpha"] = {c: 1e308 for c in CIDER_CLASS_NAMES}
    assert assess_alert(identity(), p).issue == "invalid_alpha_total"


@pytest.mark.parametrize("fusion", [None, {"decision_probability": 0.9},
                                     {"class_probabilities": {"bad": 1}}])
def test_operational_absence_does_not_remove_raw_candidate(fusion):
    p = products()
    p["applecider_fusion"] = fusion
    result = assess_alert(identity(), p)
    assert result.issue is None
    assert result.prediction.operational_probabilities is None
    assert result.prediction.operational_issue is not None


def test_latest_valid_tie_break_and_unknown_labels():
    snapshot = snap((identity(1, "B"), products()), (identity(2, "A"), products()),
                    (identity(3, "A"), products()), (identity(4, "A", JD+0.5), {}),
                    (identity(5, "C"), {}))
    preview = build_cider_preview(snapshot)
    assert [c.prediction.identity.candid for c in preview.candidates] == [3, 1]
    assert preview.candidates[0].latest_observed.candid == 4
    assert preview.candidates[0].label_status == "unknown"
    assert preview.excluded_objects == ("C",)
    assert preview.issue_counts == {"missing_alpha": 2}
    assert preview.snapshot_id == build_cider_preview(snapshot).snapshot_id


def test_targeted_scope_does_not_claim_latest_observed():
    preview = build_cider_preview(replace(snap((identity(), products())),
                                         population=CIDER_ALPHA_PRESENT))
    assert preview.candidates[0].latest_in_scope.candid == 1
    assert preview.candidates[0].latest_observed is None


def test_empty_population():
    preview = build_cider_preview(snap())
    assert not preview.candidates and not preview.assessments
    assert preview.capability_context(requested_budget=1).candidate_count == 0


def test_actual_registry_remains_blocked():
    preview = build_cider_preview(snap((identity(), products())))
    context = preview.capability_context(requested_budget=1)
    assert context.model_identity is None
    assert context.candidate_count == 1
    fact = next(f for f in context.availability if f.capability == ModelProduct.RAW_PROBABILITIES
                and f.source == ProductSource.STORED)
    assert fact.state == AvailabilityState.UNVERIFIED
    assert fact.object_count == 1 and not fact.rows_validated
    assert fact.provenance.model.artifact_id is None
    for policy in ("random", "entropy", "margin"):
        assert assess_compatibility(policy, context).status == CompatibilityStatus.BLOCKED
