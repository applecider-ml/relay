"""Synthetic evaluator facts; no integration provider is promoted by these tests."""
from dataclasses import replace

from al_pipeline.core.capabilities import (
    AssessmentPhase, AvailabilityState, CapabilityAvailability, CapabilityContext,
    CompatibilityConstraint as C, CompatibilityStatus, ImplementationStatus, IssueReason,
    ModelIdentity, ModelProduct as M, ModelSpec, PolicyRegistry, PolicySpec, ProductProvenance,
    ProductSource, ProductSpec, Requirement, assess_compatibility,
)
import pytest


def case():
    a = ModelIdentity('fixture', model_version='v1', artifact_id='artifact',
                      checkpoint_id='checkpoint', preprocessing_id='prep', derivation_id='raw')
    b = replace(a, derivation_id='gradient')
    caps = (M.RAW_PROBABILITIES, M.CLASS_CONDITIONAL_GRADIENTS)
    models = dict(zip(caps, (a, b), strict=True))
    spec = ModelSpec('fixture', 'classification', products=tuple(
        ProductSpec(cap, (ProductSource.COMPUTED,)) for cap in caps))
    registry = PolicyRegistry((PolicySpec('fixture', 'Fixture', tuple(
        Requirement(cap, (C.SAME_MODEL,)) for cap in caps),
        implementation=ImplementationStatus.VALIDATED),))
    facts = tuple(CapabilityAvailability(cap, ProductSource.COMPUTED, AvailabilityState.AVAILABLE,
        provenance=ProductProvenance(model=model, gradient_definition='gradient',
                                     representation_id='head'), object_count=3, rows_validated=True)
        for cap, model in models.items())
    ctx = CapabilityContext(model=spec, model_identity=a, snapshot_id='snapshot',
                            candidate_count=3, requested_budget=2, phase=AssessmentPhase.PREFLIGHT,
                            availability=facts)
    return ctx, registry, models


def test_distinct_expected_recipes_and_legacy_behavior():
    ctx, reg, models = case()
    assert assess_compatibility('fixture', ctx, registry=reg).status != CompatibilityStatus.READY
    report = assess_compatibility('fixture', ctx, registry=reg, product_model_identities=models)
    assert report.status == CompatibilityStatus.READY


@pytest.mark.parametrize('bad', ['missing', 'derivation', 'checkpoint', 'artifact', 'preprocessing'])
def test_fail_closed_product_expectations(bad):
    ctx, reg, models = case()
    cap = M.CLASS_CONDITIONAL_GRADIENTS
    if bad == 'missing':
        del models[cap]
    else:
        field = bad + '_id'
        models[cap] = replace(models[cap], **{field: 'wrong'})
    report = assess_compatibility('fixture', ctx, registry=reg, product_model_identities=models)
    assert report.status != CompatibilityStatus.READY
    assert any(i.capability == cap and i.reason in (IssueReason.UNKNOWN_PROVENANCE,
               IssueReason.INCOMPATIBLE_PROVENANCE) for i in report.issues)


def test_independent_expectation_cannot_change_common_model():
    ctx, reg, models = case()
    cap = M.CLASS_CONDITIONAL_GRADIENTS
    wrong = replace(models[cap], checkpoint_id='different')
    models[cap] = wrong
    facts = (ctx.availability[0], replace(ctx.availability[1],
             provenance=replace(ctx.availability[1].provenance, model=wrong)))
    assert assess_compatibility('fixture', replace(ctx, availability=facts), registry=reg,
        product_model_identities=models).status != CompatibilityStatus.READY


def test_explicit_mapping_does_not_promote_unverified_provider():
    ctx, reg, models = case()
    f = replace(ctx.availability[1], state=AvailabilityState.UNVERIFIED,
                rows_validated=False, reason=IssueReason.PROVIDER_NOT_VALIDATED)
    report = assess_compatibility('fixture', replace(ctx, availability=(ctx.availability[0], f)),
                                  registry=reg, product_model_identities=models)
    assert report.status == CompatibilityStatus.BLOCKED
