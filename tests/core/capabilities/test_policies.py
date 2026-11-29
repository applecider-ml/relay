"""Scientific requirement declarations and registry invariants."""

import pytest

from al_pipeline.core.capabilities import (
    CompatibilityConstraint as Constraint,
    DatasetCapability as D,
    ImplementationStatus,
    ModelProduct as M,
    PolicyRegistry,
    PolicyScope,
    PolicySpec,
    Requirement,
    WorkflowCapability as W,
    get_policy,
    list_policies,
    resolve_requirements,
)
from al_pipeline.core.meta_acquisition import DEFAULT_ARMS


@pytest.mark.parametrize(
    ("policy_id", "products"),
    [
        ("random", set()),
        ("entropy", {M.RAW_PROBABILITIES}),
        ("margin", {M.RAW_PROBABILITIES}),
        ("entropy_balanced_explore", {M.RAW_PROBABILITIES, D.CLASS_COUNTS}),
        ("entropy_diversity", {M.RAW_PROBABILITIES, M.GEOMETRIC_EMBEDDINGS}),
        ("core_set", {M.GEOMETRIC_EMBEDDINGS, D.REFERENCE_EMBEDDINGS}),
        ("badge", {M.RAW_PROBABILITIES, M.PSEUDO_LABEL_GRADIENTS}),
        ("fisher_batch", {
            M.RAW_PROBABILITIES, M.CLASS_CONDITIONAL_GRADIENTS,
            D.REFERENCE_PROBABILITIES, D.REFERENCE_CLASS_CONDITIONAL_GRADIENTS,
        }),
        ("similar_fl", {M.PSEUDO_LABEL_GRADIENTS}),
        ("similar_flcg", {M.PSEUDO_LABEL_GRADIENTS, D.REFERENCE_PSEUDO_LABEL_GRADIENTS}),
        ("similar_flqmi_rare", {
            M.PSEUDO_LABEL_GRADIENTS, D.REFERENCE_PSEUDO_LABEL_GRADIENTS,
            D.CONFIRMED_LABELS, D.INITIAL_CLASS_COUNTS,
        }),
        ("bald", {M.COHERENT_PREDICTIVE_DRAWS}),
        ("batchbald", {M.COHERENT_PREDICTIVE_DRAWS}),
    ],
)
def test_single_policy_requirements(policy_id, products):
    requirements = resolve_requirements(policy_id)
    assert {r.capability for r in requirements} == products | {W.CANDIDATE_SNAPSHOT}
    assert len(requirements) == len(products) + 1


def test_registry_scope_and_stable_order():
    initial = list_policies(scope=PolicyScope.INITIAL)
    conditional = list_policies(scope=PolicyScope.CONDITIONAL)
    assert tuple(p.policy_id for p in initial) == (
        "random", "entropy", "margin", "entropy_balanced_explore", "entropy_diversity",
        "core_set", "badge", "fisher_batch", "similar_fl", "similar_flcg",
        "similar_flqmi_rare", "bald", "tailor_diversity", "uniform_mixture",
    )
    assert tuple(p.policy_id for p in conditional) == ("batchbald",)
    assert list_policies() == initial + conditional
    assert not list_policies(scope=PolicyScope.DEFERRED)
    assert all(p.implementation == ImplementationStatus.PLANNED for p in list_policies())


def test_mixed_policy_requirements_compose_existing_arms():
    assert get_policy("tailor_diversity").constituent_policies == DEFAULT_ARMS
    assert get_policy("uniform_mixture").constituent_policies == DEFAULT_ARMS
    arms = {r for arm in DEFAULT_ARMS for r in resolve_requirements(arm)}
    uniform = set(resolve_requirements("uniform_mixture"))
    tailor = set(resolve_requirements("tailor_diversity"))
    assert uniform == arms
    assert tailor == uniform | {
        Requirement(W.ACQUISITION_HISTORY), Requirement(W.ARM_ATTRIBUTION),
        Requirement(W.CONFIRMED_LABEL_FEEDBACK), Requirement(W.CONTROLLER_STATE),
        Requirement(W.CAMPAIGN_CONTEXT),
    }
    for policy_id in ("tailor_diversity", "uniform_mixture"):
        requirements = resolve_requirements(policy_id)
        assert len(requirements) == len({r.capability for r in requirements})


def test_scientific_constraints_are_not_interchangeable():
    def constraints(policy_id, capability):
        return set(next(r.constraints for r in resolve_requirements(policy_id)
                        if r.capability == capability))

    assert Constraint.RAW_PROBABILITY_CONVENTION in constraints("entropy", M.RAW_PROBABILITIES)
    assert Constraint.OBSERVATION_ALIGNMENT in constraints("entropy_diversity", M.GEOMETRIC_EMBEDDINGS)
    assert Constraint.SAME_REPRESENTATION in constraints("core_set", D.REFERENCE_EMBEDDINGS)
    assert Constraint.NONEMPTY_REFERENCE in constraints("core_set", D.REFERENCE_EMBEDDINGS)
    assert Constraint.SAME_GRADIENT_DEFINITION in constraints(
        "fisher_batch", D.REFERENCE_CLASS_CONDITIONAL_GRADIENTS
    )
    assert Constraint.SAME_GRADIENT_DEFINITION in constraints(
        "similar_flcg", D.REFERENCE_PSEUDO_LABEL_GRADIENTS
    )
    assert Constraint.COHERENT_DRAWS in constraints("bald", M.COHERENT_PREDICTIVE_DRAWS)
    assert Constraint.COHERENT_DRAWS in constraints("batchbald", M.COHERENT_PREDICTIVE_DRAWS)
    assert Constraint.NONEMPTY_REFERENCE not in constraints("entropy_balanced_explore", D.CLASS_COUNTS)
    assert Constraint.SAME_MODEL not in constraints("entropy_balanced_explore", D.CLASS_COUNTS)
    assert Constraint.NONEMPTY_REFERENCE in constraints("similar_flqmi_rare", D.INITIAL_CLASS_COUNTS)
    assert Constraint.OBSERVATION_ALIGNMENT not in constraints("fisher_batch", D.REFERENCE_PROBABILITIES)


@pytest.mark.parametrize("policy_id", ["unknown", "direct", "anchoral", "fisher", "dirichlet_mi"])
def test_unregistered_policy_lookup_fails_explicitly(policy_id):
    with pytest.raises(KeyError, match="Unknown acquisition policy"):
        get_policy(policy_id)


def test_custom_registry_unions_constraints_in_deterministic_order():
    first = PolicySpec("first", "First", (
        Requirement(M.RAW_PROBABILITIES, (Constraint.SAME_MODEL,)),
        Requirement(W.CANDIDATE_SNAPSHOT),
    ))
    second = PolicySpec("second", "Second", (
        Requirement(M.RAW_PROBABILITIES, (Constraint.CLASS_ALIGNMENT, Constraint.SAME_MODEL)),
    ), constituent_policies=("first",))
    combined = PolicySpec("combined", "Combined", constituent_policies=("first", "second"))
    registry = PolicyRegistry((first, second, combined))
    expected = (
        Requirement(M.RAW_PROBABILITIES, (Constraint.SAME_MODEL, Constraint.CLASS_ALIGNMENT)),
        Requirement(W.CANDIDATE_SNAPSHOT),
    )
    assert registry.resolve_requirements("combined") == expected
    assert registry.resolve_requirements("combined") == expected
    assert registry.list_policies() == (first, second, combined)


def test_duplicate_policy_identifier_rejected():
    p = PolicySpec("a", "A")
    with pytest.raises(ValueError, match="Duplicate policy identifier"):
        PolicyRegistry((p, p))


def test_unknown_constituent_rejected():
    with pytest.raises(KeyError, match="missing"):
        PolicyRegistry((PolicySpec("a", "A", constituent_policies=("missing",)),))


@pytest.mark.parametrize("policies", [
    (PolicySpec("a", "A", constituent_policies=("a",)),),
    (PolicySpec("a", "A", constituent_policies=("b",)),
     PolicySpec("b", "B", constituent_policies=("a",))),
])
def test_cyclic_constituents_rejected(policies):
    with pytest.raises(ValueError, match="Cyclic policy dependencies"):
        PolicyRegistry(policies)


def test_registry_rejects_untyped_declarations_and_scope():
    with pytest.raises(TypeError, match="PolicySpec"):
        PolicyRegistry(("random",))
    with pytest.raises(TypeError, match="PolicyScope"):
        list_policies(scope="initial")
