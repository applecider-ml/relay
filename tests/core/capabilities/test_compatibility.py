"""Compatibility discovery and preflight using synthetic provider facts."""

from dataclasses import replace

import pytest

from al_pipeline.core.capabilities import (
    AssessmentPhase as Phase,
    AvailabilityState as State,
    CapabilityAvailability as Fact,
    CapabilityContext,
    CompatibilityStatus as Status,
    DatasetCapability as D,
    DatasetSpec,
    ImplementationStatus as Implementation,
    IssueReason as Reason,
    ModelIdentity,
    ModelProduct as M,
    ModelSpec,
    PolicyRegistry,
    ProductProvenance as Provenance,
    ProductSource as Source,
    ProductSpec,
    WorkflowCapabilities,
    WorkflowCapability as W,
    assess_compatibility,
    list_policies,
)


REGISTRY = PolicyRegistry(replace(p, implementation=Implementation.VALIDATED) for p in list_policies())
IDENTITY = ModelIdentity("synthetic", "v1", artifact_id="onnx-hash", preprocessing_id="prep-v1",
                         checkpoint_id="canonical-checkpoint")
CLASSES = ("a", "b", "c")


def _spec(cap):
    return ProductSpec(cap, (Source.STORED,))


def _fact(cap, **changes):
    provenance = Provenance(
        model=IDENTITY, taxonomy_id="taxonomy", class_names=CLASSES,
        representation_id="geometric-space" if cap in (M.GEOMETRIC_EMBEDDINGS, D.REFERENCE_EMBEDDINGS)
        else "head-space", gradient_definition="predictive-nll-v1", probability_convention="raw",
        sampler_id="shared-mask-v1", draw_ids=("draw-1", "draw-2"), snapshot_id="snapshot",
        dataset_id="initial" if cap == D.INITIAL_CLASS_COUNTS else "reference",
        dataset_version="v1", row_set_id="reference-rows",
    )
    return replace(Fact(cap, Source.STORED, State.AVAILABLE, provenance=provenance,
                        object_count=5 if isinstance(cap, D) else 10,
                        rows_validated=True, confirmed_reference=True, coherent_draws=True,
                        rare_reference_count=2 if cap == D.CONFIRMED_LABELS else None), **changes)


def _context(*caps, phase=Phase.PREFLIGHT, **changes):
    model = ModelSpec("synthetic", "categorical_classification", supported_surveys=("survey",),
                      taxonomy_id="taxonomy", class_names=CLASSES,
                      products=tuple(_spec(c) for c in caps if isinstance(c, M)))
    dataset = DatasetSpec("reference", "v1", "confirmed", "taxonomy",
                          tuple(_spec(c) for c in caps if isinstance(c, D) and c != D.INITIAL_CLASS_COUNTS))
    initial = DatasetSpec("initial", "v1", "train", "taxonomy",
                          tuple(_spec(c) for c in caps if c == D.INITIAL_CLASS_COUNTS))
    workflow = WorkflowCapabilities(tuple(_spec(c) for c in (W.CANDIDATE_SNAPSHOT, *caps)
                                         if isinstance(c, W)))
    return replace(CapabilityContext(
        model=model, dataset=dataset, initial_dataset=initial, workflow=workflow,
        availability=tuple(_fact(c) for c in (W.CANDIDATE_SNAPSHOT, *caps)),
        model_identity=IDENTITY, survey="survey", snapshot_id="snapshot", candidate_count=10,
        requested_budget=3, phase=phase,
    ), **changes)


def _change(context, cap, **changes):
    return replace(context, availability=tuple(replace(f, **changes) if f.capability == cap else f
                                                for f in context.availability))


def _provenance(context, cap, **changes):
    fact = next(f for f in context.availability if f.capability == cap)
    return _change(context, cap, provenance=replace(fact.provenance, **changes))


def _assess(policy, context):
    return assess_compatibility(policy, context, registry=REGISTRY)


def _reason(report, reason, cap=None):
    assert any(i.reason == reason and (cap is None or i.capability == cap) for i in report.issues)


@pytest.mark.parametrize("policy", ["random", "entropy", "margin", "entropy_balanced_explore",
    "entropy_diversity", "core_set", "badge", "fisher_batch", "similar_fl", "similar_flcg",
    "similar_flqmi_rare", "bald", "tailor_diversity", "uniform_mixture", "batchbald"])
def test_all_policy_contracts_can_be_satisfied(policy):
    caps = [r.capability for r in REGISTRY.resolve_requirements(policy)
            if r.capability != W.CANDIDATE_SNAPSHOT]
    assert _assess(policy, _context(*caps)).status == Status.READY


def test_default_integration_is_not_yet_implemented():
    report = assess_compatibility("entropy", _context(M.RAW_PROBABILITIES))
    assert report.status == Status.BLOCKED
    _reason(report, Reason.POLICY_NOT_IMPLEMENTED)


def test_conditional_batchbald_is_not_implicitly_enabled_by_draws():
    report = assess_compatibility("batchbald", _context(M.COHERENT_PREDICTIVE_DRAWS))
    _reason(report, Reason.POLICY_NOT_IMPLEMENTED)


def test_no_model_product_needed_for_random():
    assert _assess("random", _context(model=None, model_identity=None)).status == Status.READY


def test_unsupported_model_product_is_incompatible():
    report = _assess("bald", _context(M.DIRICHLET_CONCENTRATIONS))
    assert report.status == Status.INCOMPATIBLE
    _reason(report, Reason.NOT_SUPPORTED, M.COHERENT_PREDICTIVE_DRAWS)


def test_declared_product_does_not_prove_availability():
    context = _context(M.RAW_PROBABILITIES)
    context = replace(context, availability=context.availability[:1])
    report = _assess("entropy", context)
    assert report.status == Status.BLOCKED
    _reason(report, Reason.AVAILABILITY_UNVERIFIED, M.RAW_PROBABILITIES)


def test_unauthorized_source_is_not_used():
    context = _change(_context(M.RAW_PROBABILITIES), M.RAW_PROBABILITIES,
                      state=State.UNAVAILABLE, reason=Reason.ACCESS_DENIED)
    report = _assess("entropy", context)
    assert report.status == Status.BLOCKED
    _reason(report, Reason.ACCESS_DENIED)


@pytest.mark.parametrize("change,reason", [
    ({"taxonomy_id": "wrong"}, Reason.INCOMPATIBLE_TAXONOMY),
    ({"class_names": tuple(reversed(CLASSES))}, Reason.INCOMPATIBLE_PROVENANCE),
    ({"snapshot_id": "other"}, Reason.INCOMPATIBLE_PROVENANCE),
    ({"probability_convention": "calibrated"}, Reason.INCOMPATIBLE_PROVENANCE),
    ({"model": replace(IDENTITY, checkpoint_id="other")}, Reason.INCOMPATIBLE_PROVENANCE),
    ({"model": replace(IDENTITY, preprocessing_id="other")}, Reason.INCOMPATIBLE_PROVENANCE),
])
def test_prediction_provenance_mismatches(change, reason):
    report = _assess("entropy", _provenance(_context(M.RAW_PROBABILITIES), M.RAW_PROBABILITIES, **change))
    assert report.status == Status.INCOMPATIBLE
    _reason(report, reason)


def test_unknown_checkpoint_and_artifact_fail_closed():
    context = _provenance(_context(M.RAW_PROBABILITIES), M.RAW_PROBABILITIES,
                          model=replace(IDENTITY, checkpoint_id=None, artifact_id=None))
    report = _assess("entropy", context)
    assert report.status == Status.BLOCKED
    _reason(report, Reason.UNKNOWN_PROVENANCE)


def test_canonical_checkpoint_can_link_validated_artifacts():
    context = _provenance(_context(M.RAW_PROBABILITIES), M.RAW_PROBABILITIES,
                          model=replace(IDENTITY, artifact_id="pytorch-hash"))
    assert _assess("entropy", context).status == Status.READY


def test_discovery_is_not_preflight():
    context = _change(_context(M.RAW_PROBABILITIES), M.RAW_PROBABILITIES, rows_validated=False)
    assert _assess("entropy", replace(context, phase=Phase.DISCOVERY)).status == Status.READY
    _reason(_assess("entropy", context), Reason.PROVIDER_NOT_VALIDATED)


def test_partial_candidate_coverage_is_not_silently_ranked():
    context = _change(_context(M.RAW_PROBABILITIES), M.RAW_PROBABILITIES, object_count=9)
    _reason(_assess("entropy", context), Reason.INVALID_PRODUCT)


@pytest.mark.parametrize("budget,reason", [(0, Reason.INVALID_CONFIGURATION), (11, Reason.INSUFFICIENT_CANDIDATES),
                                           (None, Reason.AVAILABILITY_UNVERIFIED)])
def test_preflight_budget(budget, reason):
    _reason(_assess("random", _context(requested_budget=budget)), reason)


def test_survey_mismatch():
    _reason(_assess("random", _context(survey="other")), Reason.INCOMPATIBLE_SURVEY)


def test_missing_reference_not_empty_reference():
    context = _context(M.RAW_PROBABILITIES, D.CLASS_COUNTS)
    _reason(_assess("entropy_balanced_explore", replace(context, dataset=None)), Reason.DATASET_UNAVAILABLE)
    empty = _change(context, D.CLASS_COUNTS, object_count=0)
    assert _assess("entropy_balanced_explore", empty).status == Status.READY


def test_counts_do_not_depend_on_weights():
    context = _provenance(_context(M.RAW_PROBABILITIES, D.CLASS_COUNTS), D.CLASS_COUNTS, model=None)
    assert _assess("entropy_balanced_explore", context).status == Status.READY


def test_reference_identity_is_checked():
    context = _provenance(_context(M.RAW_PROBABILITIES, D.CLASS_COUNTS), D.CLASS_COUNTS, dataset_version="old")
    _reason(_assess("entropy_balanced_explore", context), Reason.INCOMPATIBLE_PROVENANCE)


def test_core_set_requires_nonempty_confirmed_reference():
    context = _context(M.GEOMETRIC_EMBEDDINGS, D.REFERENCE_EMBEDDINGS)
    _reason(_assess("core_set", _change(context, D.REFERENCE_EMBEDDINGS, object_count=0)), Reason.INSUFFICIENT_REFERENCE)
    _reason(_assess("core_set", _change(context, D.REFERENCE_EMBEDDINGS, confirmed_reference=False)), Reason.INVALID_PRODUCT)


def test_core_set_cannot_mix_feature_spaces():
    context = _provenance(_context(M.GEOMETRIC_EMBEDDINGS, D.REFERENCE_EMBEDDINGS),
                          D.REFERENCE_EMBEDDINGS, representation_id="wrong")
    assert _assess("core_set", context).status == Status.INCOMPATIBLE


def _alternate(context, cap, **provenance):
    model = replace(context.model, products=tuple(
        ProductSpec(cap, (Source.STORED, Source.COMPUTED)) if p.capability == cap else p
        for p in context.model.products))
    fact = _fact(cap, source=Source.COMPUTED, state=State.COMPUTABLE, rows_validated=False)
    fact = replace(fact, provenance=replace(fact.provenance, **provenance))
    return replace(context, model=model, availability=(*context.availability, fact))


def test_prefer_valid_stored_products_and_fall_back_to_computation():
    context = _alternate(_context(M.RAW_PROBABILITIES), M.RAW_PROBABILITIES)
    assert _assess("entropy", context).status == Status.READY
    context = _provenance(context, M.RAW_PROBABILITIES, snapshot_id="wrong")
    # _provenance modifies both facts; restore the computed fact's expected epoch.
    context = replace(context, availability=(*context.availability[:-1],
                      _fact(M.RAW_PROBABILITIES, source=Source.COMPUTED, state=State.COMPUTABLE)))
    assert _assess("entropy", context).status == Status.REQUIRES_COMPUTATION


def test_recompute_when_joint_representation_incompatible():
    context = _provenance(_context(M.GEOMETRIC_EMBEDDINGS, D.REFERENCE_EMBEDDINGS),
                          M.GEOMETRIC_EMBEDDINGS, representation_id="old")
    context = _alternate(context, M.GEOMETRIC_EMBEDDINGS)
    assert _assess("core_set", context).status == Status.REQUIRES_COMPUTATION


def test_missing_alternative_is_blocked_not_intrinsic_incompatibility():
    context = _alternate(_context(M.RAW_PROBABILITIES), M.RAW_PROBABILITIES)
    context = _provenance(context, M.RAW_PROBABILITIES, snapshot_id="wrong")
    context = replace(context, availability=context.availability[:-1])
    report = _assess("entropy", context)
    assert report.status == Status.BLOCKED
    _reason(report, Reason.AVAILABILITY_UNVERIFIED)


def test_bald_needs_coherent_draw_attestation_and_identities():
    context = _context(M.COHERENT_PREDICTIVE_DRAWS)
    _reason(_assess("bald", _change(context, M.COHERENT_PREDICTIVE_DRAWS, coherent_draws=None)),
            Reason.PROVIDER_NOT_VALIDATED)
    _reason(_assess("bald", _provenance(context, M.COHERENT_PREDICTIVE_DRAWS, draw_ids=("one",))),
            Reason.UNKNOWN_PROVENANCE)


def test_fisher_checks_gradient_definition_and_reference_row_set():
    context = _context(M.RAW_PROBABILITIES, M.CLASS_CONDITIONAL_GRADIENTS,
                       D.REFERENCE_PROBABILITIES, D.REFERENCE_CLASS_CONDITIONAL_GRADIENTS)
    cap = D.REFERENCE_CLASS_CONDITIONAL_GRADIENTS
    _reason(_assess("fisher_batch", _provenance(context, cap, gradient_definition="other")),
            Reason.INCOMPATIBLE_PROVENANCE)
    _reason(_assess("fisher_batch", _provenance(context, cap, row_set_id="other")),
            Reason.INCOMPATIBLE_PROVENANCE)


def test_rare_targets_require_initial_counts_and_nonempty_query():
    context = _context(M.PSEUDO_LABEL_GRADIENTS, D.REFERENCE_PSEUDO_LABEL_GRADIENTS,
                       D.CONFIRMED_LABELS, D.INITIAL_CLASS_COUNTS)
    _reason(_assess("similar_flqmi_rare", replace(context, initial_dataset=None)), Reason.DATASET_UNAVAILABLE)
    _reason(_assess("similar_flqmi_rare", _change(context, D.CONFIRMED_LABELS, rare_reference_count=0)),
            Reason.INSUFFICIENT_REFERENCE)


def test_tailor_feedback_does_not_block_uniform_mixture():
    caps = [r.capability for r in REGISTRY.resolve_requirements("uniform_mixture")
            if r.capability != W.CANDIDATE_SNAPSHOT]
    context = _context(*caps)
    assert _assess("uniform_mixture", context).status == Status.READY
    report = _assess("tailor_diversity", context)
    assert report.status == Status.BLOCKED
    _reason(report, Reason.WORKFLOW_UNAVAILABLE, W.CONFIRMED_LABEL_FEEDBACK)


def test_reports_multiple_missing_requirements():
    report = _assess("fisher_batch", _context())
    _reason(report, Reason.NOT_SUPPORTED, M.RAW_PROBABILITIES)
    _reason(report, Reason.DATASET_UNAVAILABLE, D.REFERENCE_PROBABILITIES)


@pytest.mark.parametrize("class_count", [5, 8])
def test_class_count_is_not_fixed(class_count):
    names = tuple(f"class-{i}" for i in range(class_count))
    context = _context(M.RAW_PROBABILITIES, D.CLASS_COUNTS)
    context = replace(context, model=replace(context.model, class_names=names))
    context = _provenance(context, M.RAW_PROBABILITIES, class_names=names)
    context = _provenance(context, D.CLASS_COUNTS, class_names=names)
    assert _assess("entropy_balanced_explore", context).status == Status.READY


def test_geometry_reference_taxonomy_is_checked():
    context = _context(M.GEOMETRIC_EMBEDDINGS, D.REFERENCE_EMBEDDINGS)
    context = replace(context, dataset=replace(context.dataset, taxonomy_id="different"))
    _reason(_assess("core_set", context), Reason.INCOMPATIBLE_TAXONOMY)


def test_new_validation_fields_reject_invalid_values():
    with pytest.raises(TypeError, match="rows_validated"):
        _fact(M.RAW_PROBABILITIES, rows_validated="yes")
    with pytest.raises(ValueError, match="rare_reference_count"):
        _fact(D.CONFIRMED_LABELS, rare_reference_count=6)


def test_unknown_count_coverage_is_not_a_verified_empty_population():
    context = _context(M.RAW_PROBABILITIES, D.CLASS_COUNTS)
    unknown = _change(context, D.CLASS_COUNTS, object_count=None)
    report = _assess("entropy_balanced_explore", unknown)
    assert report.status == Status.BLOCKED
    _reason(report, Reason.AVAILABILITY_UNVERIFIED, D.CLASS_COUNTS)
    assert _assess("entropy_balanced_explore", replace(unknown, phase=Phase.DISCOVERY)).status == (
        Status.READY
    )
    assert _assess("entropy_balanced_explore", _change(context, D.CLASS_COUNTS, object_count=0)).status == (
        Status.READY
    )


def test_known_pair_mismatch_reported_even_when_other_requirements_missing():
    context = _context(M.RAW_PROBABILITIES, M.CLASS_CONDITIONAL_GRADIENTS,
                       D.REFERENCE_CLASS_CONDITIONAL_GRADIENTS)
    context = _provenance(context, D.REFERENCE_CLASS_CONDITIONAL_GRADIENTS,
                          gradient_definition="different")
    report = _assess("fisher_batch", context)
    _reason(report, Reason.DATASET_UNAVAILABLE, D.REFERENCE_PROBABILITIES)
    _reason(report, Reason.INCOMPATIBLE_PROVENANCE, D.REFERENCE_CLASS_CONDITIONAL_GRADIENTS)
    assert report.status == Status.INCOMPATIBLE


def test_missing_pair_member_does_not_imply_unknown_peer_provenance():
    context = _context(D.REFERENCE_EMBEDDINGS)
    report = _assess("core_set", context)
    _reason(report, Reason.NOT_SUPPORTED, M.GEOMETRIC_EMBEDDINGS)
    assert not any(i.reason == Reason.UNKNOWN_PROVENANCE
                   and i.capability == D.REFERENCE_EMBEDDINGS for i in report.issues)


def test_capability_registry_imports_without_optional_integrations():
    import subprocess
    import sys

    script = """
import importlib.abc
import sys

class BlockOptionalImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(("al_pipeline.astronomy", "applecider", "torch", "hyrax",
                                "flare", "astropy", "pandas", "matplotlib", "sklearn")):
            raise AssertionError("Unexpected optional import: " + fullname)

sys.meta_path.insert(0, BlockOptionalImports())
from al_pipeline.core.capabilities import CapabilityContext, assess_compatibility, list_policies
assert len(list_policies()) == 15
assert assess_compatibility("random", CapabilityContext()).status.value == "blocked"
"""
    subprocess.run([sys.executable, "-c", script], check=True)
