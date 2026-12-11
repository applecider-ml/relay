"""Assess acquisition requirements against declarations and validated provider facts.

No data access, numerical validation, inference or state mutation occurs here.
A preflight report is only as reliable as the facts supplied for its snapshot.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from itertools import product

from al_pipeline.core.capabilities.policies import DEFAULT_POLICY_REGISTRY, PolicyRegistry
from al_pipeline.core.capabilities.types import (
    AssessmentPhase,
    AvailabilityState,
    Capability,
    CapabilityAvailability,
    CapabilityContext,
    CompatibilityConstraint as Constraint,
    CompatibilityIssue,
    CompatibilityReport,
    CompatibilityStatus,
    DatasetCapability,
    DatasetSpec,
    ImplementationStatus,
    IssueReason,
    ModelIdentity,
    ModelProduct,
    PolicyScope,
    ProductProvenance,
    ProductSource,
    ProductSpec,
    Requirement,
    WorkflowCapability,
)

_INCOMPATIBLE = {
    IssueReason.NOT_SUPPORTED, IssueReason.INCOMPATIBLE_TASK,
    IssueReason.INCOMPATIBLE_SURVEY, IssueReason.INCOMPATIBLE_TAXONOMY,
    IssueReason.INCOMPATIBLE_PROVENANCE,
}
_GRADIENTS = {
    ModelProduct.PSEUDO_LABEL_GRADIENTS, ModelProduct.CLASS_CONDITIONAL_GRADIENTS,
    DatasetCapability.REFERENCE_PSEUDO_LABEL_GRADIENTS,
    DatasetCapability.REFERENCE_CLASS_CONDITIONAL_GRADIENTS,
}
_SOURCE_ORDER = {ProductSource.STORED: 0, ProductSource.PROVIDED: 1, ProductSource.COMPUTED: 2}


def _issue(
    reason: IssueReason, capability: Capability | None = None, detail: str | None = None,
) -> CompatibilityIssue:
    return CompatibilityIssue(reason, capability, detail)


def _compare(
    actual: object, expected: object, capability: Capability, field: str,
    mismatch: IssueReason = IssueReason.INCOMPATIBLE_PROVENANCE,
) -> list[CompatibilityIssue]:
    if actual is None or expected is None or actual == () or expected == ():
        return [_issue(IssueReason.UNKNOWN_PROVENANCE, capability, field)]
    if actual != expected:
        return [_issue(mismatch, capability, field)]
    return []


def _dataset(context: CapabilityContext, capability: Capability) -> DatasetSpec | None:
    if capability == DatasetCapability.INITIAL_CLASS_COUNTS:
        return context.initial_dataset
    return context.dataset


def _declaration(
    context: CapabilityContext, capability: Capability,
) -> tuple[tuple[ProductSpec, ...], IssueReason]:
    if isinstance(capability, ModelProduct):
        if context.model is None:
            return (), IssueReason.AVAILABILITY_UNVERIFIED
        return context.model.products, IssueReason.NOT_SUPPORTED
    if isinstance(capability, DatasetCapability):
        dataset = _dataset(context, capability)
        return (() if dataset is None else dataset.capabilities), IssueReason.DATASET_UNAVAILABLE
    return context.workflow.capabilities, IssueReason.WORKFLOW_UNAVAILABLE


def _model_issues(
    actual: ModelIdentity | None, expected: ModelIdentity | None, capability: Capability,
) -> list[CompatibilityIssue]:
    if actual is None or expected is None:
        return [_issue(IssueReason.UNKNOWN_PROVENANCE, capability, "model identity")]
    issues = _compare(actual.model_id, expected.model_id, capability, "model id")
    issues += _compare(
        actual.preprocessing_id, expected.preprocessing_id, capability, "preprocessing identity"
    )
    # A canonical checkpoint identity can connect independently validated runtime
    # exports. Without it, require the same concrete artifact, not a version name.
    if actual.checkpoint_id is not None and expected.checkpoint_id is not None:
        issues += _compare(actual.checkpoint_id, expected.checkpoint_id, capability, "checkpoint")
    else:
        issues += _compare(actual.artifact_id, expected.artifact_id, capability, "artifact")
    for name in ("model_version", "derivation_id"):
        value = getattr(expected, name)
        if value is not None:
            issues += _compare(getattr(actual, name), value, capability, name)
    return issues


def _fact_issues(
    requirement: Requirement, fact: CapabilityAvailability, context: CapabilityContext,
    product_model_identities: Mapping[Capability, ModelIdentity] | None = None,
) -> list[CompatibilityIssue]:
    cap = requirement.capability
    constraints = requirement.constraints
    issues = []
    provenance = fact.provenance or ProductProvenance()
    model = context.model
    preflight = context.phase == AssessmentPhase.PREFLIGHT
    actual = fact.state == AvailabilityState.AVAILABLE

    if isinstance(cap, DatasetCapability):
        dataset = _dataset(context, cap)
        if dataset is None:
            return [_issue(IssueReason.DATASET_UNAVAILABLE, cap)]
        issues += _compare(provenance.dataset_id, dataset.dataset_id, cap, "dataset id")
        issues += _compare(provenance.dataset_version, dataset.version, cap, "dataset version")
        if Constraint.SAME_TAXONOMY in constraints:
            issues += _compare(
                provenance.taxonomy_id, dataset.taxonomy_id, cap, "dataset taxonomy",
                IssueReason.INCOMPATIBLE_TAXONOMY,
            )
    if Constraint.SAME_MODEL in constraints:
        if product_model_identities is None:
            issues += _model_issues(provenance.model, context.model_identity, cap)
        else:
            expected = product_model_identities.get(cap)
            if expected is None or expected.derivation_id is None:
                issues.append(_issue(IssueReason.UNKNOWN_PROVENANCE, cap, "product model/derivation"))
            else:
                issues += _model_issues(provenance.model, expected, cap)
                # Explicit recipes remain tied to the independently resolved model.
                base = context.model_identity
                issues += _model_issues(expected, None if base is None else replace(base, derivation_id=None), cap)
                if expected.artifact_id is not None:
                    issues += _compare(provenance.model.artifact_id if provenance.model else None,
                                       expected.artifact_id, cap, "product artifact")
                if expected.artifact_version is not None:
                    issues += _compare(provenance.model.artifact_version if provenance.model else None,
                                       expected.artifact_version, cap, "product artifact version")
    if Constraint.OBSERVATION_ALIGNMENT in constraints:
        if preflight or context.snapshot_id is not None:
            issues += _compare(provenance.snapshot_id, context.snapshot_id, cap, "snapshot")
    if Constraint.SAME_TAXONOMY in constraints:
        issues += _compare(
            provenance.taxonomy_id, model.taxonomy_id if model else None, cap, "taxonomy",
            IssueReason.INCOMPATIBLE_TAXONOMY,
        )
    if Constraint.CLASS_ALIGNMENT in constraints:
        issues += _compare(provenance.class_names, model.class_names if model else (), cap,
                           "ordered classes")
    if Constraint.RAW_PROBABILITY_CONVENTION in constraints:
        issues += _compare(provenance.probability_convention, "raw", cap, "probability convention")
    if cap in _GRADIENTS:
        if not provenance.gradient_definition or not provenance.representation_id:
            issues.append(_issue(IssueReason.UNKNOWN_PROVENANCE, cap, "gradient/head definition"))
    if cap in (ModelProduct.GEOMETRIC_EMBEDDINGS, DatasetCapability.REFERENCE_EMBEDDINGS):
        if not provenance.representation_id:
            issues.append(_issue(IssueReason.UNKNOWN_PROVENANCE, cap, "representation identity"))
    if Constraint.COHERENT_DRAWS in constraints:
        if fact.coherent_draws is not True:
            reason = (IssueReason.INVALID_PRODUCT if fact.coherent_draws is False
                      else IssueReason.PROVIDER_NOT_VALIDATED)
            issues.append(_issue(reason, cap, "shared model draws"))
        if not provenance.sampler_id or (actual and len(provenance.draw_ids) < 2):
            issues.append(_issue(IssueReason.UNKNOWN_PROVENANCE, cap, "sampler/draw identities"))
    if Constraint.CONFIRMED_REFERENCE in constraints and fact.confirmed_reference is not True:
        reason = (IssueReason.INVALID_PRODUCT if fact.confirmed_reference is False
                  else IssueReason.AVAILABILITY_UNVERIFIED)
        issues.append(_issue(reason, cap, "confirmed reference membership"))
    if (preflight and actual and Constraint.CONFIRMED_REFERENCE in constraints
            and fact.object_count is None):
        issues.append(_issue(IssueReason.AVAILABILITY_UNVERIFIED, cap, "reference coverage"))
    if Constraint.NONEMPTY_REFERENCE in constraints:
        if fact.object_count == 0:
            issues.append(_issue(IssueReason.INSUFFICIENT_REFERENCE, cap, "empty reference"))
    if Constraint.NONEMPTY_RARE_REFERENCE in constraints:
        if fact.rare_reference_count == 0:
            issues.append(_issue(IssueReason.INSUFFICIENT_REFERENCE, cap, "empty rare query set"))
        elif preflight and actual and fact.rare_reference_count is None:
            issues.append(_issue(IssueReason.AVAILABILITY_UNVERIFIED, cap, "rare query coverage"))
    if cap == WorkflowCapability.CANDIDATE_SNAPSHOT and (preflight or context.snapshot_id is not None):
        issues += _compare(provenance.snapshot_id, context.snapshot_id, cap, "snapshot")
    if preflight and actual:
        if not fact.rows_validated:
            issues.append(_issue(IssueReason.PROVIDER_NOT_VALIDATED, cap, "actual input validation"))
        if isinstance(cap, ModelProduct) or cap == WorkflowCapability.CANDIDATE_SNAPSHOT:
            if fact.object_count is None:
                issues.append(_issue(IssueReason.AVAILABILITY_UNVERIFIED, cap, "candidate coverage"))
            elif context.candidate_count is not None and fact.object_count != context.candidate_count:
                issues.append(_issue(IssueReason.INVALID_PRODUCT, cap, "incomplete candidate coverage"))
    return issues


def _pair_issues(
    requirements: tuple[Requirement, ...],
    selected: dict[Capability, CapabilityAvailability],
    preflight: bool,
    strict_product_models: bool = False,
) -> list[CompatibilityIssue]:
    issues = []
    for requirement in requirements:
        cap = requirement.capability
        constraints = requirement.constraints
        if cap not in selected:
            continue
        ref = selected[cap]
        rp = ref.provenance or ProductProvenance()
        if Constraint.SAME_REPRESENTATION in constraints:
            candidate = selected.get(ModelProduct.GEOMETRIC_EMBEDDINGS)
            if candidate is None:
                continue
            issues += _compare(rp.representation_id,
                               candidate.provenance.representation_id if candidate and candidate.provenance else None,
                               cap, "candidate/reference representation")
            if strict_product_models:
                issues += _model_issues(rp.model, candidate.provenance.model if candidate.provenance else None, cap)
        if Constraint.SAME_GRADIENT_DEFINITION in constraints:
            peer = {
                DatasetCapability.REFERENCE_PSEUDO_LABEL_GRADIENTS: ModelProduct.PSEUDO_LABEL_GRADIENTS,
                DatasetCapability.REFERENCE_CLASS_CONDITIONAL_GRADIENTS: ModelProduct.CLASS_CONDITIONAL_GRADIENTS,
            }.get(cap)
            candidate = selected.get(peer)
            if candidate is None:
                continue
            cp = candidate.provenance if candidate and candidate.provenance else ProductProvenance()
            issues += _compare(rp.gradient_definition, cp.gradient_definition, cap, "gradient definition")
            issues += _compare(rp.representation_id, cp.representation_id, cap, "gradient head space")
            if strict_product_models:
                issues += _model_issues(rp.model, cp.model, cap)
    # Products consumed jointly must describe the same reference rows. Counts
    # may cover a larger confirmed population and initial counts are separate.
    for left, right in (
        (DatasetCapability.REFERENCE_PROBABILITIES, DatasetCapability.REFERENCE_CLASS_CONDITIONAL_GRADIENTS),
        (DatasetCapability.CONFIRMED_LABELS, DatasetCapability.REFERENCE_PSEUDO_LABEL_GRADIENTS),
    ):
        a, b = selected.get(left), selected.get(right)
        if a is None or b is None:
            continue
        ap, bp = a.provenance or ProductProvenance(), b.provenance or ProductProvenance()
        if preflight and a.state == b.state == AvailabilityState.AVAILABLE:
            issues += _compare(ap.row_set_id, bp.row_set_id, right, "reference row set")
            issues += _compare(a.object_count, b.object_count, right, "reference row count")
        elif ap.row_set_id is not None and bp.row_set_id is not None:
            issues += _compare(ap.row_set_id, bp.row_set_id, right, "reference row set")
    return issues


def assess_compatibility(
    policy_id: str,
    context: CapabilityContext,
    *,
    registry: PolicyRegistry = DEFAULT_POLICY_REGISTRY,
    product_model_identities: Mapping[Capability, ModelIdentity] | None = None,
) -> CompatibilityReport:
    """Evaluate the requested policy without retrieving products or executing it.

    Explicit product_model_identities bind independent derivations per capability;
    omitted identities do not fall back to the common model.

    Available products are preferred to computation. Alternative sources are
    considered together so a stale cached representation cannot mask a valid
    recomputation path. Missing facts fail closed. READY during discovery is
    provisional; READY during preflight requires provider validation of inputs.
    """
    if not isinstance(context, CapabilityContext):
        raise TypeError("Expected CapabilityContext.")
    requirements = registry.resolve_requirements(policy_id)
    # None preserves the legacy single-model contract. An explicitly supplied
    # mapping never falls back to that contract for an omitted requirement.
    if product_model_identities is not None:
        if not isinstance(product_model_identities, Mapping):
            raise TypeError("Expected product model identity mapping.")
        product_model_identities = dict(product_model_identities)
        allowed = {r.capability for r in requirements if Constraint.SAME_MODEL in r.constraints}
        if any(cap not in allowed or not isinstance(cap, (ModelProduct, DatasetCapability))
               or not isinstance(model, ModelIdentity)
               for cap, model in product_model_identities.items()):
            raise ValueError("Invalid product model identity mapping.")
    issues = []
    seen: set[str] = set()
    incompatible = False

    def check_policy(current: str) -> None:
        if current in seen:
            return
        seen.add(current)
        policy = registry.get_policy(current)
        if policy.scope == PolicyScope.DEFERRED:
            issues.append(_issue(IssueReason.OUT_OF_SCOPE, detail=current))
        if policy.implementation != ImplementationStatus.VALIDATED:
            reason = (IssueReason.POLICY_NOT_IMPLEMENTED if policy.implementation == ImplementationStatus.PLANNED
                      else IssueReason.POLICY_NOT_VALIDATED)
            issues.append(_issue(reason, detail=current))
        for constituent in policy.constituent_policies:
            check_policy(constituent)

    check_policy(policy_id)
    model = context.model
    if model and context.survey and model.supported_surveys and context.survey not in model.supported_surveys:
        issues.append(_issue(IssueReason.INCOMPATIBLE_SURVEY, detail="selected survey"))
        incompatible = True
    if context.requested_budget == 0:
        issues.append(_issue(IssueReason.INVALID_CONFIGURATION, detail="budget must be positive"))
    if (context.candidate_count is not None and context.requested_budget is not None
            and context.requested_budget > context.candidate_count):
        issues.append(_issue(IssueReason.INSUFFICIENT_CANDIDATES))
    preflight = context.phase == AssessmentPhase.PREFLIGHT
    if preflight and model and model.supported_surveys and context.survey is None:
        issues.append(_issue(IssueReason.AVAILABILITY_UNVERIFIED, detail="selected survey"))
    if preflight and any(v is None for v in (context.snapshot_id, context.candidate_count, context.requested_budget)):
        issues.append(_issue(IssueReason.AVAILABILITY_UNVERIFIED, detail="snapshot, count and budget"))

    options: dict[Capability, list[CapabilityAvailability]] = {}
    declared_source_counts: dict[Capability, int] = {}
    for requirement in requirements:
        cap = requirement.capability
        if Constraint.CATEGORICAL_CLASSIFICATION in requirement.constraints:
            if model is None:
                issues.append(_issue(IssueReason.AVAILABILITY_UNVERIFIED, cap, "model declaration"))
            elif model.task not in ("classification", "categorical_classification", "multiclass_classification"):
                issues.append(_issue(IssueReason.INCOMPATIBLE_TASK, cap))
                incompatible = True
            elif len(model.class_names) < 2:
                issues.append(_issue(IssueReason.INVALID_CONFIGURATION, cap, "categorical class space"))
        declarations, missing_reason = _declaration(context, cap)
        declaration = next((p for p in declarations if p.capability == cap), None)
        if declaration is None:
            issues.append(_issue(missing_reason, cap))
            incompatible |= missing_reason in _INCOMPATIBLE
            continue
        declared_source_counts[cap] = len(declaration.sources)
        facts = [f for f in context.availability
                 if f.capability == cap and f.source in declaration.sources]
        valid = []
        failures = []
        # A rejected cached product is not proof that a planned alternative
        # is scientifically impossible. Distinguish all-source mismatch.
        source_mismatches = []
        for fact in facts:
            if fact.state in (AvailabilityState.UNAVAILABLE, AvailabilityState.UNVERIFIED):
                failures.append(_issue(fact.reason, cap, fact.source.value))
                source_mismatches.append(fact.reason in _INCOMPATIBLE)
                continue
            errors = _fact_issues(requirement, fact, context, product_model_identities)
            if errors:
                failures.extend(errors)
                source_mismatches.append(any(i.reason in _INCOMPATIBLE for i in errors))
            else:
                valid.append(fact)
        if valid:
            options[cap] = sorted(valid, key=lambda f: (f.state != AvailabilityState.AVAILABLE, _SOURCE_ORDER[f.source]))
        else:
            missing_sources = set(declaration.sources) - {f.source for f in facts}
            failures.extend(_issue(IssueReason.AVAILABILITY_UNVERIFIED, cap, source.value)
                            for source in declaration.sources if source in missing_sources)
            issues.extend(failures)
            incompatible |= bool(source_mismatches) and all(source_mismatches) and not missing_sources

    computation = False
    # The current registry has few products with at most three sources each.
    # Check known joint constraints even when unrelated requirements are missing.
    # Missing members of a pair are already reported by the individual checks.
    if options:
        best_cost = None
        pair_failures = []
        pair_mismatches = []
        linked = {
            cap for cap in options if cap in (
                ModelProduct.GEOMETRIC_EMBEDDINGS,
                ModelProduct.PSEUDO_LABEL_GRADIENTS,
                ModelProduct.CLASS_CONDITIONAL_GRADIENTS,
                DatasetCapability.REFERENCE_EMBEDDINGS,
                DatasetCapability.REFERENCE_PSEUDO_LABEL_GRADIENTS,
                DatasetCapability.REFERENCE_CLASS_CONDITIONAL_GRADIENTS,
                DatasetCapability.REFERENCE_PROBABILITIES,
                DatasetCapability.CONFIRMED_LABELS,
            )
        }
        # Independent products can use their first (preferred) source.
        choices = [facts if cap in linked else facts[:1] for cap, facts in options.items()]
        for combination in product(*choices):
            selected = dict(zip(options, combination, strict=True))
            cost = sum(f.state == AvailabilityState.COMPUTABLE for f in combination)
            if best_cost is not None and cost >= best_cost:
                continue
            errors = _pair_issues(requirements, selected, preflight, product_model_identities is not None)
            if errors:
                pair_failures.extend(errors)
                pair_mismatches.append(any(i.reason in _INCOMPATIBLE for i in errors))
                continue
            best_cost = cost
            if cost == 0:
                break
        if best_cost is None:
            issues.extend(pair_failures)
            # An unavailable alternative might still repair a pair mismatch.
            all_sources_usable = all(
                len(options[cap]) == declared_source_counts[cap] for cap in linked
            )
            incompatible |= all_sources_usable and all(pair_mismatches)
        else:
            computation = best_cost > 0
    issues = tuple(dict.fromkeys(issues))
    if issues:
        status = (CompatibilityStatus.INCOMPATIBLE if incompatible
                  else CompatibilityStatus.BLOCKED)
    else:
        status = CompatibilityStatus.REQUIRES_COMPUTATION if computation else CompatibilityStatus.READY
    return CompatibilityReport(policy_id, status, context.phase, issues)
