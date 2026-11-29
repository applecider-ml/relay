"""Declarations and runtime facts for acquisition capability discovery.

These records carry metadata, not numerical model products or provider handles.
A declared product is not evidence that a provider can supply it for a run.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import TypeAlias


class CapabilityCategory(StrEnum):
    MODEL = "model"
    DATASET = "dataset"
    WORKFLOW = "workflow"


class ModelProduct(StrEnum):
    RAW_PROBABILITIES = "raw_probabilities"
    CALIBRATED_PROBABILITIES = "calibrated_probabilities"
    DIRICHLET_CONCENTRATIONS = "dirichlet_concentrations"
    GEOMETRIC_EMBEDDINGS = "geometric_embeddings"
    PSEUDO_LABEL_GRADIENTS = "pseudo_label_gradients"
    CLASS_CONDITIONAL_GRADIENTS = "class_conditional_gradients"
    COHERENT_PREDICTIVE_DRAWS = "coherent_predictive_draws"


class DatasetCapability(StrEnum):
    MEMBERSHIP = "membership"
    CONFIRMED_LABELS = "confirmed_labels"
    CLASS_COUNTS = "class_counts"
    INITIAL_CLASS_COUNTS = "initial_class_counts"
    REFERENCE_PROBABILITIES = "reference_probabilities"
    REFERENCE_EMBEDDINGS = "reference_embeddings"
    REFERENCE_PSEUDO_LABEL_GRADIENTS = "reference_pseudo_label_gradients"
    REFERENCE_CLASS_CONDITIONAL_GRADIENTS = "reference_class_conditional_gradients"
    ORIGINAL_INPUTS = "original_inputs"


class WorkflowCapability(StrEnum):
    CANDIDATE_SNAPSHOT = "candidate_snapshot"
    ACQUISITION_HISTORY = "acquisition_history"
    POOL_STATE = "pool_state"
    ARM_ATTRIBUTION = "arm_attribution"
    CONFIRMED_LABEL_FEEDBACK = "confirmed_label_feedback"
    CONTROLLER_STATE = "controller_state"
    CAMPAIGN_CONTEXT = "campaign_context"
    TRAINING_ELIGIBILITY = "training_eligibility"


Capability: TypeAlias = ModelProduct | DatasetCapability | WorkflowCapability


def capability_category(capability: Capability) -> CapabilityCategory:
    """Derive the category rather than storing a second, potentially conflicting key."""
    if isinstance(capability, ModelProduct):
        return CapabilityCategory.MODEL
    if isinstance(capability, DatasetCapability):
        return CapabilityCategory.DATASET
    if isinstance(capability, WorkflowCapability):
        return CapabilityCategory.WORKFLOW
    raise TypeError("Expected a typed capability identifier.")


class ProductSource(StrEnum):
    STORED = "stored"
    COMPUTED = "computed"
    PROVIDED = "provided"


class AvailabilityState(StrEnum):
    AVAILABLE = "available"
    COMPUTABLE = "computable"
    UNAVAILABLE = "unavailable"
    UNVERIFIED = "unverified"


class PolicyScope(StrEnum):
    INITIAL = "initial"
    CONDITIONAL = "conditional"
    DEFERRED = "deferred"


class ImplementationStatus(StrEnum):
    PLANNED = "planned"
    IMPLEMENTED = "implemented"
    VALIDATED = "validated"


class AssessmentPhase(StrEnum):
    DISCOVERY = "discovery"
    PREFLIGHT = "preflight"


class CompatibilityStatus(StrEnum):
    READY = "ready"
    REQUIRES_COMPUTATION = "requires_computation"
    BLOCKED = "blocked"
    INCOMPATIBLE = "incompatible"


class IssueReason(StrEnum):
    NOT_SUPPORTED = "not_supported"
    POLICY_NOT_IMPLEMENTED = "policy_not_implemented"
    POLICY_NOT_VALIDATED = "policy_not_validated"
    PROVIDER_NOT_IMPLEMENTED = "provider_not_implemented"
    PROVIDER_NOT_VALIDATED = "provider_not_validated"
    DATASET_UNAVAILABLE = "dataset_unavailable"
    WORKFLOW_UNAVAILABLE = "workflow_unavailable"
    ACCESS_DENIED = "access_denied"
    AVAILABILITY_UNVERIFIED = "availability_unverified"
    PRODUCT_UNAVAILABLE = "product_unavailable"
    UNKNOWN_PROVENANCE = "unknown_provenance"
    INCOMPATIBLE_PROVENANCE = "incompatible_provenance"
    INCOMPATIBLE_TASK = "incompatible_task"
    INCOMPATIBLE_SURVEY = "incompatible_survey"
    INCOMPATIBLE_TAXONOMY = "incompatible_taxonomy"
    INVALID_PRODUCT = "invalid_product"
    INVALID_CONFIGURATION = "invalid_configuration"
    INSUFFICIENT_CANDIDATES = "insufficient_candidates"
    INSUFFICIENT_REFERENCE = "insufficient_reference"
    OUT_OF_SCOPE = "out_of_scope"


class CompatibilityConstraint(StrEnum):
    CATEGORICAL_CLASSIFICATION = "categorical_classification"
    SAME_TAXONOMY = "same_taxonomy"
    CLASS_ALIGNMENT = "class_alignment"
    SAME_MODEL = "same_model"
    SAME_REPRESENTATION = "same_representation"
    OBSERVATION_ALIGNMENT = "observation_alignment"
    RAW_PROBABILITY_CONVENTION = "raw_probability_convention"
    SAME_GRADIENT_DEFINITION = "same_gradient_definition"
    COHERENT_DRAWS = "coherent_draws"
    CONFIRMED_REFERENCE = "confirmed_reference"
    NONEMPTY_REFERENCE = "nonempty_reference"
    NONEMPTY_RARE_REFERENCE = "nonempty_rare_reference"


def _identifier(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string.")


def _identifiers(values: tuple[str, ...], name: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must be a sequence of identifiers.")
    values = tuple(values)
    for value in values:
        _identifier(value, name)
    if len(set(values)) != len(values):
        raise ValueError(f"{name} must be unique.")
    return values


def _enum(value: object, enum_type: type[StrEnum], name: str) -> None:
    if not isinstance(value, enum_type):
        raise TypeError(f"{name} must be a {enum_type.__name__}.")


@dataclass(frozen=True, slots=True)
class ProductSpec:
    """Advertised capability and possible sources, independent of provider health."""

    capability: Capability
    sources: tuple[ProductSource, ...]

    def __post_init__(self) -> None:
        capability_category(self.capability)
        sources = tuple(self.sources)
        if not sources or len(set(sources)) != len(sources):
            raise ValueError("Product sources must be nonempty and unique.")
        for source in sources:
            _enum(source, ProductSource, "source")
        object.__setattr__(self, "sources", sources)


def _products(
    products: tuple[ProductSpec, ...], category: CapabilityCategory
) -> tuple[ProductSpec, ...]:
    products = tuple(products)
    for product in products:
        if not isinstance(product, ProductSpec):
            raise TypeError("Expected ProductSpec declarations.")
        if capability_category(product.capability) != category:
            raise ValueError(f"Expected {category.value} capabilities.")
    if len({p.capability for p in products}) != len(products):
        raise ValueError("Capability declarations must be unique.")
    return products


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Model-specific declaration; no actual weights or product arrays are stored."""

    model_id: str
    task: str
    supported_surveys: tuple[str, ...] = ()
    required_modalities: tuple[str, ...] = ()
    taxonomy_id: str | None = None
    class_names: tuple[str, ...] = ()
    inference_modes: tuple[str, ...] = ()
    products: tuple[ProductSpec, ...] = ()

    def __post_init__(self) -> None:
        _identifier(self.model_id, "model_id")
        _identifier(self.task, "task")
        if self.taxonomy_id is not None:
            _identifier(self.taxonomy_id, "taxonomy_id")
        for name in ("supported_surveys", "required_modalities", "class_names", "inference_modes"):
            object.__setattr__(self, name, _identifiers(getattr(self, name), name))
        object.__setattr__(self, "products", _products(self.products, CapabilityCategory.MODEL))


@dataclass(frozen=True, slots=True)
class DatasetSpec:
    """Versioned dataset or acquisition-reference population declaration."""

    dataset_id: str
    version: str
    split: str
    taxonomy_id: str | None = None
    capabilities: tuple[ProductSpec, ...] = ()

    def __post_init__(self) -> None:
        for name in ("dataset_id", "version", "split"):
            _identifier(getattr(self, name), name)
        if self.taxonomy_id is not None:
            _identifier(self.taxonomy_id, "taxonomy_id")
        object.__setattr__(
            self, "capabilities", _products(self.capabilities, CapabilityCategory.DATASET)
        )


@dataclass(frozen=True, slots=True)
class WorkflowCapabilities:
    """Declared capabilities of the surrounding execution environment."""

    capabilities: tuple[ProductSpec, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "capabilities", _products(self.capabilities, CapabilityCategory.WORKFLOW)
        )


@dataclass(frozen=True, slots=True)
class ModelIdentity:
    """Resolved model and preprocessing identifiers; None denotes unknown provenance."""

    model_id: str
    model_version: str | None = None
    artifact_version: str | None = None
    artifact_id: str | None = None
    preprocessing_id: str | None = None
    derivation_id: str | None = None
    checkpoint_id: str | None = None

    def __post_init__(self) -> None:
        _identifier(self.model_id, "model_id")
        for name in (
            "model_version", "artifact_version", "artifact_id", "preprocessing_id", "derivation_id",
            "checkpoint_id",
        ):
            value = getattr(self, name)
            if value is not None:
                _identifier(value, name)


@dataclass(frozen=True, slots=True)
class ProductProvenance:
    """Product-level identities, not a substitute for row-level alignment checks."""

    model: ModelIdentity | None = None
    taxonomy_id: str | None = None
    class_names: tuple[str, ...] = ()
    representation_id: str | None = None
    gradient_definition: str | None = None
    probability_convention: str | None = None
    sampler_id: str | None = None
    draw_ids: tuple[str, ...] = ()
    snapshot_id: str | None = None
    dataset_id: str | None = None
    dataset_version: str | None = None
    row_set_id: str | None = None

    def __post_init__(self) -> None:
        if self.model is not None and not isinstance(self.model, ModelIdentity):
            raise TypeError("model must be a ModelIdentity.")
        for name in (
            "taxonomy_id", "representation_id", "gradient_definition",
            "probability_convention", "sampler_id", "snapshot_id", "dataset_id", "dataset_version",
            "row_set_id",
        ):
            value = getattr(self, name)
            if value is not None:
                _identifier(value, name)
        for name in ("class_names", "draw_ids"):
            object.__setattr__(self, name, _identifiers(getattr(self, name), name))


@dataclass(frozen=True, slots=True)
class CapabilityAvailability:
    """A source-specific runtime fact reported by an authorized integration.

    AVAILABLE and COMPUTABLE imply an authorized, validated source for the
    assessed context. object_count is the known number of distinct objects
    covered by the product, not its array size. None means unknown coverage.
    rows_validated attests that the provider checked actual numerical values,
    identities, row ordering and coverage for this context. A metadata report
    cannot itself establish those facts. confirmed_reference and coherent_draws
    are explicit provider attestations; rare_reference_count is the size of the
    validated rare query set when applicable.
    """

    capability: Capability
    source: ProductSource
    state: AvailabilityState
    provenance: ProductProvenance | None = None
    reason: IssueReason | None = None
    object_count: int | None = None
    rows_validated: bool = False
    confirmed_reference: bool | None = None
    coherent_draws: bool | None = None
    rare_reference_count: int | None = None

    def __post_init__(self) -> None:
        capability_category(self.capability)
        _enum(self.source, ProductSource, "source")
        _enum(self.state, AvailabilityState, "state")
        if self.provenance is not None and not isinstance(self.provenance, ProductProvenance):
            raise TypeError("provenance must be ProductProvenance.")
        if self.object_count is not None and (
            type(self.object_count) is not int or self.object_count < 0
        ):
            raise ValueError("object_count must be a nonnegative integer or None.")
        for name in ("rows_validated", "confirmed_reference", "coherent_draws"):
            value = getattr(self, name)
            if not isinstance(value, bool) and (value is not None or name == "rows_validated"):
                raise TypeError(f"{name} must be a boolean or, where applicable, None.")
        if self.rare_reference_count is not None and (
            type(self.rare_reference_count) is not int or self.rare_reference_count < 0
            or (self.object_count is not None and self.rare_reference_count > self.object_count)
        ):
            raise ValueError("rare_reference_count must be within known reference coverage.")
        usable = self.state in (AvailabilityState.AVAILABLE, AvailabilityState.COMPUTABLE)
        if usable and self.reason is not None:
            raise ValueError("Usable capabilities must not carry a blocking reason.")
        if not usable:
            _enum(self.reason, IssueReason, "reason for unavailable or unverified capability")
        if self.state == AvailabilityState.COMPUTABLE and self.source != ProductSource.COMPUTED:
            raise ValueError("Computable capabilities must have a computed source.")


@dataclass(frozen=True, slots=True)
class Requirement:
    """One capability required by a policy, with typed scientific constraints."""

    capability: Capability
    constraints: tuple[CompatibilityConstraint, ...] = ()

    def __post_init__(self) -> None:
        capability_category(self.capability)
        constraints = tuple(self.constraints)
        for constraint in constraints:
            _enum(constraint, CompatibilityConstraint, "constraint")
        if len(set(constraints)) != len(constraints):
            raise ValueError("Requirement constraints must be unique.")
        object.__setattr__(self, "constraints", constraints)

    @property
    def category(self) -> CapabilityCategory:
        return capability_category(self.capability)


@dataclass(frozen=True, slots=True)
class PolicySpec:
    """Acquisition requirements and scope, independent of any concrete model."""

    policy_id: str
    display_name: str
    requirements: tuple[Requirement, ...] = ()
    constituent_policies: tuple[str, ...] = ()
    scope: PolicyScope = PolicyScope.INITIAL
    implementation: ImplementationStatus = ImplementationStatus.PLANNED

    def __post_init__(self) -> None:
        _identifier(self.policy_id, "policy_id")
        _identifier(self.display_name, "display_name")
        _enum(self.scope, PolicyScope, "scope")
        _enum(self.implementation, ImplementationStatus, "implementation")
        requirements = tuple(self.requirements)
        if not all(isinstance(r, Requirement) for r in requirements):
            raise TypeError("Expected Requirement records.")
        if len(set(requirements)) != len(requirements):
            raise ValueError("Policy requirements must be unique.")
        object.__setattr__(self, "requirements", requirements)
        object.__setattr__(
            self, "constituent_policies",
            _identifiers(self.constituent_policies, "constituent_policies"),
        )


@dataclass(frozen=True, slots=True)
class CapabilityContext:
    """Declarations and source-specific facts for a particular assessment.

    dataset is the current reference population; initial_dataset is its initial
    reference population when needed (e.g. fixed rare-class targets). A missing
    runtime fact or dataset is unknown, not an empty numerical product.
    """

    model: ModelSpec | None = None
    dataset: DatasetSpec | None = None
    initial_dataset: DatasetSpec | None = None
    workflow: WorkflowCapabilities = WorkflowCapabilities()
    availability: tuple[CapabilityAvailability, ...] = ()
    model_identity: ModelIdentity | None = None
    survey: str | None = None
    snapshot_id: str | None = None
    candidate_count: int | None = None
    requested_budget: int | None = None
    phase: AssessmentPhase = AssessmentPhase.DISCOVERY

    def __post_init__(self) -> None:
        for name, cls in (
            ("model", ModelSpec),
            ("dataset", DatasetSpec),
            ("initial_dataset", DatasetSpec),
            ("model_identity", ModelIdentity),
        ):
            value = getattr(self, name)
            if value is not None and not isinstance(value, cls):
                raise TypeError(f"{name} must be a {cls.__name__}.")
        if not isinstance(self.workflow, WorkflowCapabilities):
            raise TypeError("workflow must be WorkflowCapabilities.")
        _enum(self.phase, AssessmentPhase, "phase")
        if self.model_identity is not None and (
            self.model is None or self.model.model_id != self.model_identity.model_id
        ):
            raise ValueError("Resolved model identity must match the model declaration.")
        for name in ("survey", "snapshot_id"):
            value = getattr(self, name)
            if value is not None:
                _identifier(value, name)
        for name in ("candidate_count", "requested_budget"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError(f"{name} must be a nonnegative integer or None.")
        facts = tuple(self.availability)
        if not all(isinstance(fact, CapabilityAvailability) for fact in facts):
            raise TypeError("Expected CapabilityAvailability records.")
        if len({(fact.capability, fact.source) for fact in facts}) != len(facts):
            raise ValueError("Availability facts must be unique per capability and source.")
        object.__setattr__(self, "availability", facts)


@dataclass(frozen=True, slots=True)
class CompatibilityIssue:
    """Machine-readable reason; optional detail is intended for authorized consumers."""

    reason: IssueReason
    capability: Capability | None = None
    detail: str | None = None

    def __post_init__(self) -> None:
        _enum(self.reason, IssueReason, "reason")
        if self.capability is not None:
            capability_category(self.capability)
        if self.detail is not None:
            _identifier(self.detail, "detail")


@dataclass(frozen=True, slots=True)
class CompatibilityReport:
    """Assessment outcome; discovery readiness is not authorization to execute."""

    policy_id: str
    status: CompatibilityStatus
    phase: AssessmentPhase
    issues: tuple[CompatibilityIssue, ...] = ()

    def __post_init__(self) -> None:
        _identifier(self.policy_id, "policy_id")
        _enum(self.status, CompatibilityStatus, "status")
        _enum(self.phase, AssessmentPhase, "phase")
        issues = tuple(self.issues)
        if not all(isinstance(issue, CompatibilityIssue) for issue in issues):
            raise TypeError("Expected CompatibilityIssue records.")
        blocked = self.status in (CompatibilityStatus.BLOCKED, CompatibilityStatus.INCOMPATIBLE)
        if blocked and not issues:
            raise ValueError("Blocked or incompatible reports must explain why.")
        if not blocked and issues:
            raise ValueError("Nonblocking reports must not contain blocking issues.")
        object.__setattr__(self, "issues", issues)
