"""Offline integration checks for the BOOM AppleCiDEr capability declaration."""

from dataclasses import replace

import pytest

from al_pipeline.astronomy.boom.capabilities import (
    BOOM_CIDER_MODEL_KEY,
    CIDER_CLASS_NAMES,
    CIDER_EXPECTED_ONNX_IDENTITY,
    CIDER_FUSION_SPEC,
    cider_fusion_discovery_context,
)
from al_pipeline.core.capabilities import (
    AssessmentPhase,
    AvailabilityState,
    CapabilityAvailability,
    CompatibilityStatus,
    DatasetCapability,
    ImplementationStatus,
    IssueReason,
    ModelProduct,
    PolicyRegistry,
    ProductProvenance,
    ProductSource,
    WorkflowCapability,
    assess_compatibility,
    list_policies,
)


def test_pinned_model_declaration():
    spec = CIDER_FUSION_SPEC
    assert BOOM_CIDER_MODEL_KEY == "cider"
    assert spec.model_id == "cider_mid"
    assert spec.task == "multiclass_classification"
    assert spec.supported_surveys == ("ZTF",)
    assert spec.required_modalities == ("photometry", "metadata", "image_triplet")
    assert spec.taxonomy_id == "cider_8class_v1"
    assert spec.class_names == CIDER_CLASS_NAMES == (
        "AGN-like", "Accreting WD Var", "Other Stellar Var", "TDE", "Ia-like SN",
        "Stripped Envelope SN", "H-rich CCSN", "Superluminous SN",
    )
    assert "onnx_deterministic" in spec.inference_modes
    assert "pytorch_mc_dropout" in spec.inference_modes


def test_expected_identity_is_not_resolved_provenance():
    expected = CIDER_EXPECTED_ONNX_IDENTITY
    assert expected.model_id == CIDER_FUSION_SPEC.model_id
    assert expected.model_version == "prod8_mid"
    assert expected.artifact_version == "plus_embedding"
    assert expected.artifact_id == (
        "6f8b8d8aea02e714942d793e7ae7b0fdc152f2fa0fb94170b7e682b37ed5f570"
    )
    assert expected.preprocessing_id is None
    assert expected.checkpoint_id is None
    assert expected.derivation_id is None
    assert cider_fusion_discovery_context().model_identity is None


def test_existing_and_planned_products_have_explicit_sources():
    products = {p.capability: p.sources for p in CIDER_FUSION_SPEC.products}
    assert len(products) == 7
    assert products[ModelProduct.CALIBRATED_PROBABILITIES] == (ProductSource.STORED,)
    for cap in (
        ModelProduct.RAW_PROBABILITIES, ModelProduct.DIRICHLET_CONCENTRATIONS,
        ModelProduct.GEOMETRIC_EMBEDDINGS, ModelProduct.PSEUDO_LABEL_GRADIENTS,
        ModelProduct.CLASS_CONDITIONAL_GRADIENTS, ModelProduct.COHERENT_PREDICTIVE_DRAWS,
    ):
        assert products[cap] == (ProductSource.STORED, ProductSource.COMPUTED)


def test_discovery_context_never_fabricates_products_or_reference_datasets():
    context = cider_fusion_discovery_context()
    assert context.phase == AssessmentPhase.DISCOVERY
    assert context.model is CIDER_FUSION_SPEC
    assert context.survey == "ZTF"
    assert context.dataset is None and context.initial_dataset is None
    assert context.snapshot_id is None and context.candidate_count is None
    assert context.requested_budget is None
    declarations = (*context.model.products, *context.workflow.capabilities)
    assert {(f.capability, f.source) for f in context.availability} == {
        (p.capability, source) for p in declarations for source in p.sources
    }
    for fact in context.availability:
        assert fact.state == AvailabilityState.UNVERIFIED
        assert fact.reason == IssueReason.PROVIDER_NOT_IMPLEMENTED
        assert fact.provenance is None and fact.object_count is None
        assert not fact.rows_validated
        assert fact.coherent_draws is None


@pytest.mark.parametrize("policy_id", [p.policy_id for p in list_policies()])
def test_every_default_policy_is_blocked_not_incompatible(policy_id):
    report = assess_compatibility(policy_id, cider_fusion_discovery_context())
    assert report.status == CompatibilityStatus.BLOCKED
    assert any(i.reason == IssueReason.POLICY_NOT_IMPLEMENTED for i in report.issues)
    assert any(
        i.capability == WorkflowCapability.CANDIDATE_SNAPSHOT
        and i.reason == IssueReason.PROVIDER_NOT_IMPLEMENTED
        for i in report.issues
    )
    assert all(i.reason != IssueReason.NOT_SUPPORTED for i in report.issues)


@pytest.mark.parametrize("policy_id,capability", [
    ("entropy_balanced_explore", DatasetCapability.CLASS_COUNTS),
    ("core_set", DatasetCapability.REFERENCE_EMBEDDINGS),
    ("fisher_batch", DatasetCapability.REFERENCE_CLASS_CONDITIONAL_GRADIENTS),
    ("similar_flqmi_rare", DatasetCapability.INITIAL_CLASS_COUNTS),
])
def test_reference_dependencies_remain_unknown(policy_id, capability):
    report = assess_compatibility(policy_id, cider_fusion_discovery_context())
    assert any(i.capability == capability and i.reason == IssueReason.DATASET_UNAVAILABLE
               for i in report.issues)
    assert all(i.reason != IssueReason.INSUFFICIENT_REFERENCE for i in report.issues)


def test_tailor_requires_workflow_not_yet_declared():
    report = assess_compatibility("tailor_diversity", cider_fusion_discovery_context())
    for cap in (WorkflowCapability.ARM_ATTRIBUTION, WorkflowCapability.CONFIRMED_LABEL_FEEDBACK,
                WorkflowCapability.CONTROLLER_STATE, WorkflowCapability.CAMPAIGN_CONTEXT):
        assert any(i.capability == cap and i.reason == IssueReason.WORKFLOW_UNAVAILABLE
                   for i in report.issues)


def test_other_survey_is_not_advertised():
    context = replace(cider_fusion_discovery_context(), survey="Rubin")
    report = assess_compatibility("entropy", context)
    assert report.status == CompatibilityStatus.INCOMPATIBLE
    assert any(i.reason == IssueReason.INCOMPATIBLE_SURVEY for i in report.issues)


@pytest.mark.parametrize("policy_id", ["random", "entropy", "margin"])
def test_basic_controls_can_use_synthetic_validated_products_without_l0(policy_id):
    # Synthetic identity and facts, not live BOOM validation or permission.
    identity = replace(
        CIDER_EXPECTED_ONNX_IDENTITY, artifact_id="synthetic-artifact",
        preprocessing_id="synthetic-preprocessing",
    )
    provenance = ProductProvenance(
        model=identity, taxonomy_id=CIDER_FUSION_SPEC.taxonomy_id,
        class_names=CIDER_CLASS_NAMES, probability_convention="raw", snapshot_id="synthetic",
    )
    base = cider_fusion_discovery_context()
    validated = (
        CapabilityAvailability(
            WorkflowCapability.CANDIDATE_SNAPSHOT, ProductSource.PROVIDED,
            AvailabilityState.AVAILABLE, provenance=provenance,
            object_count=5, rows_validated=True,
        ),
        CapabilityAvailability(
            ModelProduct.RAW_PROBABILITIES, ProductSource.STORED,
            AvailabilityState.AVAILABLE, provenance=provenance,
            object_count=5, rows_validated=True,
        ),
    )
    registry = PolicyRegistry(
        replace(p, implementation=ImplementationStatus.VALIDATED) for p in list_policies()
    )
    context = replace(
        base, availability=validated, model_identity=identity,
        snapshot_id="synthetic", candidate_count=5, requested_budget=2,
        phase=AssessmentPhase.PREFLIGHT,
    )
    assert assess_compatibility(policy_id, context, registry=registry).status == (
        CompatibilityStatus.READY
    )
