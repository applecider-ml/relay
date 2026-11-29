"""Tests for metadata-only capability contracts."""

from dataclasses import FrozenInstanceError

import pytest

from al_pipeline.core.capabilities import (
    AssessmentPhase,
    AvailabilityState,
    CapabilityAvailability,
    CapabilityCategory,
    CapabilityContext,
    CompatibilityConstraint,
    CompatibilityIssue,
    CompatibilityReport,
    CompatibilityStatus,
    DatasetCapability,
    DatasetSpec,
    ImplementationStatus,
    IssueReason,
    ModelIdentity,
    ModelProduct,
    ModelSpec,
    PolicyScope,
    PolicySpec,
    ProductProvenance,
    ProductSource,
    ProductSpec,
    Requirement,
    WorkflowCapabilities,
    WorkflowCapability,
)


def test_category_is_derived_from_typed_capability():
    assert Requirement(ModelProduct.RAW_PROBABILITIES).category == CapabilityCategory.MODEL
    assert Requirement(DatasetCapability.CLASS_COUNTS).category == CapabilityCategory.DATASET
    assert Requirement(WorkflowCapability.POOL_STATE).category == CapabilityCategory.WORKFLOW
    with pytest.raises(TypeError):
        Requirement("raw_probabilities")


def test_declaration_is_not_availability():
    model = ModelSpec(
        model_id="example", task="classification",
        products=(ProductSpec(ModelProduct.RAW_PROBABILITIES, (ProductSource.STORED,)),),
    )
    context = CapabilityContext(model=model)
    assert context.model == model
    assert context.availability == ()
    assert context.dataset is None
    assert context.model_identity is None
    assert context.candidate_count is None
    assert context.phase == AssessmentPhase.DISCOVERY


def test_stored_and_computed_sources_can_have_distinct_states():
    capability = ModelProduct.GEOMETRIC_EMBEDDINGS
    model = ModelSpec("example", "classification", products=(
        ProductSpec(capability, (ProductSource.STORED, ProductSource.COMPUTED)),
    ))
    stored = CapabilityAvailability(
        capability, ProductSource.STORED, AvailabilityState.UNAVAILABLE,
        reason=IssueReason.PRODUCT_UNAVAILABLE,
    )
    computed = CapabilityAvailability(
        capability, ProductSource.COMPUTED, AvailabilityState.COMPUTABLE
    )
    context = CapabilityContext(model=model, availability=(stored, computed))
    assert context.availability == (stored, computed)
    with pytest.raises(ValueError, match="unique per capability and source"):
        CapabilityContext(model=model, availability=(stored, stored))


@pytest.mark.parametrize("state", [AvailabilityState.UNAVAILABLE, AvailabilityState.UNVERIFIED])
def test_missing_fact_requires_reason(state):
    with pytest.raises(TypeError, match="reason"):
        CapabilityAvailability(ModelProduct.RAW_PROBABILITIES, ProductSource.STORED, state)


def test_usable_fact_cannot_claim_a_blocking_reason():
    with pytest.raises(ValueError, match="blocking reason"):
        CapabilityAvailability(
            ModelProduct.RAW_PROBABILITIES, ProductSource.STORED, AvailabilityState.AVAILABLE,
            reason=IssueReason.ACCESS_DENIED,
        )
    with pytest.raises(ValueError, match="computed source"):
        CapabilityAvailability(
            ModelProduct.RAW_PROBABILITIES, ProductSource.STORED, AvailabilityState.COMPUTABLE
        )


def test_dataset_and_workflow_declarations_cannot_contain_model_capabilities():
    product = ProductSpec(ModelProduct.RAW_PROBABILITIES, (ProductSource.STORED,))
    with pytest.raises(ValueError, match="dataset capabilities"):
        DatasetSpec("reference", "v1", "train", capabilities=(product,))
    with pytest.raises(ValueError, match="workflow capabilities"):
        WorkflowCapabilities((product,))
    dataset_product = ProductSpec(DatasetCapability.CLASS_COUNTS, (ProductSource.STORED,))
    with pytest.raises(ValueError, match="model capabilities"):
        ModelSpec("example", "classification", products=(dataset_product,))


def test_initial_and_current_reference_datasets_are_distinct():
    initial = DatasetSpec("initial", "v1", "train")
    reference = DatasetSpec("reference", "v2", "confirmed")
    context = CapabilityContext(dataset=reference, initial_dataset=initial, candidate_count=0)
    assert context.initial_dataset == initial
    assert context.dataset == reference
    assert context.candidate_count == 0


def test_class_order_is_preserved_and_inputs_are_copied():
    classes = ["z", "a", "m"]
    sources = [ProductSource.STORED]
    product = ProductSpec(ModelProduct.RAW_PROBABILITIES, sources)
    products = [product]
    model = ModelSpec("example", "classification", class_names=classes, products=products)
    classes.reverse()
    products.clear()
    sources.clear()
    assert model.class_names == ("z", "a", "m")
    assert model.products == (product,)
    assert product.sources == (ProductSource.STORED,)
    with pytest.raises(FrozenInstanceError):
        model.model_id = "changed"


def test_invalid_declarations_are_rejected():
    product = ProductSpec(ModelProduct.RAW_PROBABILITIES, (ProductSource.STORED,))
    with pytest.raises(ValueError, match="unique"):
        ModelSpec("example", "classification", products=(product, product))
    with pytest.raises(ValueError, match="unique"):
        ModelSpec("example", "classification", class_names=("a", "a"))
    with pytest.raises(ValueError, match="nonempty"):
        ProductSpec(ModelProduct.RAW_PROBABILITIES, ())
    with pytest.raises(ValueError, match="nonempty"):
        DatasetSpec("reference", "", "train")


def test_provenance_distinguishes_bundle_and_artifact_and_draw_order():
    identity = ModelIdentity("example", "bundle", "export", "sha256:example", "prep-v1")
    provenance = ProductProvenance(
        model=identity, taxonomy_id="taxonomy", class_names=("b", "a"),
        sampler_id="sampler-v1", draw_ids=("draw-2", "draw-1"), snapshot_id="snapshot",
    )
    assert provenance.model.model_version == "bundle"
    assert provenance.model.artifact_version == "export"
    assert provenance.model.artifact_id == "sha256:example"
    assert provenance.draw_ids == ("draw-2", "draw-1")
    assert ModelIdentity("example").artifact_id is None
    with pytest.raises(ValueError, match="unique"):
        ProductProvenance(draw_ids=("draw-1", "draw-1"))
    with pytest.raises(ValueError, match="match the model"):
        CapabilityContext(model=ModelSpec("other", "classification"), model_identity=identity)


def test_policy_scope_and_implementation_are_independent():
    requirement = Requirement(
        ModelProduct.COHERENT_PREDICTIVE_DRAWS, (CompatibilityConstraint.COHERENT_DRAWS,)
    )
    policy = PolicySpec("example", "Example", (requirement,), scope=PolicyScope.CONDITIONAL)
    assert policy.implementation == ImplementationStatus.PLANNED
    assert policy.scope == PolicyScope.CONDITIONAL
    assert policy.requirements == (requirement,)
    with pytest.raises(ValueError, match="unique"):
        PolicySpec("example", "Example", (requirement, requirement))


def test_report_requires_structured_blocking_reasons():
    issue = CompatibilityIssue(IssueReason.DATASET_UNAVAILABLE, DatasetCapability.CLASS_COUNTS)
    report = CompatibilityReport(
        "example", CompatibilityStatus.BLOCKED, AssessmentPhase.DISCOVERY, (issue,)
    )
    assert report.issues == (issue,)
    with pytest.raises(ValueError, match="explain why"):
        CompatibilityReport("example", CompatibilityStatus.BLOCKED, AssessmentPhase.DISCOVERY)
    with pytest.raises(ValueError, match="blocking issues"):
        CompatibilityReport(
            "example", CompatibilityStatus.READY, AssessmentPhase.PREFLIGHT, (issue,)
        )


@pytest.mark.parametrize("value", [-1, True, 1.5])
def test_candidate_count_is_nonnegative_integer(value):
    with pytest.raises(ValueError, match="nonnegative integer"):
        CapabilityContext(candidate_count=value)


def test_zero_reference_coverage_is_distinct_from_unknown():
    capability = DatasetCapability.CLASS_COUNTS
    available = CapabilityAvailability(
        capability, ProductSource.STORED, AvailabilityState.AVAILABLE, object_count=0
    )
    unknown = CapabilityAvailability(
        capability, ProductSource.STORED, AvailabilityState.UNVERIFIED,
        reason=IssueReason.AVAILABILITY_UNVERIFIED,
    )
    assert available.object_count == 0
    assert unknown.object_count is None
    with pytest.raises(ValueError, match="object_count"):
        CapabilityAvailability(
            capability, ProductSource.STORED, AvailabilityState.AVAILABLE, object_count=-1
        )
