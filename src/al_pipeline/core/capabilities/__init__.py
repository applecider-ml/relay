"""Model-independent acquisition capability contracts."""

from al_pipeline.core.capabilities.types import (
    AssessmentPhase,
    AvailabilityState,
    Capability,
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
    capability_category,
)
from al_pipeline.core.capabilities.policies import (
    DEFAULT_POLICY_REGISTRY,
    PolicyRegistry,
    get_policy,
    list_policies,
    resolve_requirements,
)
from al_pipeline.core.capabilities.compatibility import assess_compatibility
