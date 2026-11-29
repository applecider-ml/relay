"""Acquisition policy declarations and their compositional requirements.

Implementation status refers to the integration execution path, not the
existence of an offline scorer. Product sourcing is an execution-context
concern and is deliberately absent from the policy declarations.
"""

from __future__ import annotations

from collections.abc import Iterable
from types import MappingProxyType

from al_pipeline.core.capabilities.types import (
    Capability,
    CompatibilityConstraint as Constraint,
    DatasetCapability,
    ModelProduct,
    PolicyScope,
    PolicySpec,
    Requirement,
    WorkflowCapability,
)
from al_pipeline.core.meta_acquisition import DEFAULT_ARMS


class PolicyRegistry:
    """Ordered policy discovery and validation of constituent dependencies."""

    def __init__(self, policies: Iterable[PolicySpec]) -> None:
        by_id: dict[str, PolicySpec] = {}
        for policy in policies:
            if not isinstance(policy, PolicySpec):
                raise TypeError("Expected PolicySpec declarations.")
            if policy.policy_id in by_id:
                raise ValueError(f"Duplicate policy identifier: {policy.policy_id!r}.")
            by_id[policy.policy_id] = policy
        self._policies = MappingProxyType(by_id)
        for policy_id in by_id:
            self.resolve_requirements(policy_id)

    def get_policy(self, policy_id: str) -> PolicySpec:
        """Return a declaration, raising KeyError for an unknown identifier."""
        try:
            return self._policies[policy_id]
        except KeyError:
            raise KeyError(f"Unknown acquisition policy: {policy_id!r}.") from None

    def list_policies(self, *, scope: PolicyScope | None = None) -> tuple[PolicySpec, ...]:
        """Return declarations in registration order, not an availability shortlist."""
        if scope is not None and not isinstance(scope, PolicyScope):
            raise TypeError("scope must be a PolicyScope or None.")
        return tuple(p for p in self._policies.values() if scope is None or p.scope == scope)

    def resolve_requirements(self, policy_id: str) -> tuple[Requirement, ...]:
        """Union direct and inherited requirements, retaining every constraint."""
        constraints: dict[Capability, dict[Constraint, None]] = {}
        visited: set[str] = set()
        active: list[str] = []

        def visit(current: str) -> None:
            if current in active:
                cycle = " -> ".join((*active, current))
                raise ValueError(f"Cyclic policy dependencies: {cycle}.")
            if current in visited:
                return
            policy = self.get_policy(current)
            active.append(current)
            for requirement in policy.requirements:
                combined = constraints.setdefault(requirement.capability, {})
                combined.update(dict.fromkeys(requirement.constraints))
            for constituent in policy.constituent_policies:
                visit(constituent)
            active.pop()
            visited.add(current)

        visit(policy_id)
        return tuple(
            Requirement(capability, tuple(items)) for capability, items in constraints.items()
        )


# Candidate products must describe the chosen model and observation snapshot.
# Reference products instead describe their own dataset observations.
_CANDIDATE = (Constraint.SAME_MODEL, Constraint.OBSERVATION_ALIGNMENT)
_CLASSES = (
    Constraint.CATEGORICAL_CLASSIFICATION, Constraint.SAME_TAXONOMY, Constraint.CLASS_ALIGNMENT,
)
_RAW_CLASSES = (*_CLASSES, Constraint.RAW_PROBABILITY_CONVENTION)
_REFERENCE = (Constraint.CONFIRMED_REFERENCE, Constraint.NONEMPTY_REFERENCE)

_SNAPSHOT = Requirement(WorkflowCapability.CANDIDATE_SNAPSHOT)
_PROBABILITIES = Requirement(ModelProduct.RAW_PROBABILITIES, (*_CANDIDATE, *_RAW_CLASSES))
_EMBEDDINGS = Requirement(ModelProduct.GEOMETRIC_EMBEDDINGS, _CANDIDATE)
_PSEUDO_GRADIENTS = Requirement(ModelProduct.PSEUDO_LABEL_GRADIENTS, (*_CANDIDATE, *_RAW_CLASSES))
_CLASS_GRADIENTS = Requirement(
    ModelProduct.CLASS_CONDITIONAL_GRADIENTS, (*_CANDIDATE, *_RAW_CLASSES)
)
_DRAWS = Requirement(
    ModelProduct.COHERENT_PREDICTIVE_DRAWS, (*_CANDIDATE, *_RAW_CLASSES, Constraint.COHERENT_DRAWS)
)
_COUNTS = Requirement(DatasetCapability.CLASS_COUNTS, (*_CLASSES, Constraint.CONFIRMED_REFERENCE))
_INITIAL_COUNTS = Requirement(DatasetCapability.INITIAL_CLASS_COUNTS, (*_CLASSES, *_REFERENCE))
_LABELS = Requirement(
    DatasetCapability.CONFIRMED_LABELS, (*_CLASSES, *_REFERENCE, Constraint.NONEMPTY_RARE_REFERENCE)
)
_REFERENCE_EMBEDDINGS = Requirement(
    DatasetCapability.REFERENCE_EMBEDDINGS,
    (Constraint.SAME_MODEL, Constraint.SAME_REPRESENTATION, Constraint.SAME_TAXONOMY, *_REFERENCE),
)
_REFERENCE_PROBABILITIES = Requirement(
    DatasetCapability.REFERENCE_PROBABILITIES, (Constraint.SAME_MODEL, *_RAW_CLASSES, *_REFERENCE)
)
_REFERENCE_PSEUDO_GRADIENTS = Requirement(
    DatasetCapability.REFERENCE_PSEUDO_LABEL_GRADIENTS,
    (Constraint.SAME_MODEL, *_RAW_CLASSES, Constraint.SAME_GRADIENT_DEFINITION, *_REFERENCE),
)
_REFERENCE_CLASS_GRADIENTS = Requirement(
    DatasetCapability.REFERENCE_CLASS_CONDITIONAL_GRADIENTS,
    (Constraint.SAME_MODEL, *_RAW_CLASSES, Constraint.SAME_GRADIENT_DEFINITION, *_REFERENCE),
)


def _policy(
    policy_id: str,
    display_name: str,
    *requirements: Requirement,
    constituent_policies: tuple[str, ...] = (),
    scope: PolicyScope = PolicyScope.INITIAL,
) -> PolicySpec:
    return PolicySpec(
        policy_id=policy_id,
        display_name=display_name,
        requirements=(_SNAPSHOT, *requirements),
        constituent_policies=constituent_policies,
        scope=scope,
    )


# All integration execution paths start PLANNED. Offline algorithms and their
# tests remain independently usable; their existence is not broker validation.
DEFAULT_POLICY_REGISTRY = PolicyRegistry((
    _policy("random", "Random"),
    _policy("entropy", "Entropy", _PROBABILITIES),
    _policy("margin", "Margin", _PROBABILITIES),
    _policy("entropy_balanced_explore", "Entropy-balanced exploration", _PROBABILITIES, _COUNTS),
    _policy("entropy_diversity", "Entropy-diversity", _PROBABILITIES, _EMBEDDINGS),
    _policy("core_set", "Core-set", _EMBEDDINGS, _REFERENCE_EMBEDDINGS),
    _policy("badge", "BADGE", _PROBABILITIES, _PSEUDO_GRADIENTS),
    _policy(
        "fisher_batch", "Fisher-batch", _PROBABILITIES, _CLASS_GRADIENTS,
        _REFERENCE_PROBABILITIES, _REFERENCE_CLASS_GRADIENTS,
    ),
    _policy("similar_fl", "SIMILAR-FL", _PSEUDO_GRADIENTS),
    _policy("similar_flcg", "SIMILAR-FLCG", _PSEUDO_GRADIENTS, _REFERENCE_PSEUDO_GRADIENTS),
    _policy(
        "similar_flqmi_rare", "SIMILAR-FLQMI-Rare", _PSEUDO_GRADIENTS,
        _REFERENCE_PSEUDO_GRADIENTS, _LABELS, _INITIAL_COUNTS,
    ),
    _policy("bald", "BALD", _DRAWS),
    _policy(
        "tailor_diversity", "TAILOR",
        Requirement(WorkflowCapability.ACQUISITION_HISTORY),
        Requirement(WorkflowCapability.ARM_ATTRIBUTION),
        Requirement(WorkflowCapability.CONFIRMED_LABEL_FEEDBACK),
        Requirement(WorkflowCapability.CONTROLLER_STATE),
        Requirement(WorkflowCapability.CAMPAIGN_CONTEXT), constituent_policies=DEFAULT_ARMS,
    ),
    _policy("uniform_mixture", "Uniform mixture", constituent_policies=DEFAULT_ARMS),
    _policy("batchbald", "BatchBALD", _DRAWS, scope=PolicyScope.CONDITIONAL),
))


def get_policy(policy_id: str) -> PolicySpec:
    """Look up a policy in the default integration registry."""
    return DEFAULT_POLICY_REGISTRY.get_policy(policy_id)


def list_policies(*, scope: PolicyScope | None = None) -> tuple[PolicySpec, ...]:
    """List default policy declarations, optionally filtered by scope."""
    return DEFAULT_POLICY_REGISTRY.list_policies(scope=scope)


def resolve_requirements(policy_id: str) -> tuple[Requirement, ...]:
    """Resolve direct and constituent requirements in the default registry."""
    return DEFAULT_POLICY_REGISTRY.resolve_requirements(policy_id)
