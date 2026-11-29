"""Capability declaration for BOOM's existing ZTF AppleCiDEr fusion model.

The declaration includes planned additional inference products. It is not a
live deployment manifest, a provider, or authorization to run acquisition.
"""

from al_pipeline.core.capabilities import (
    AvailabilityState,
    CapabilityAvailability,
    CapabilityContext,
    IssueReason,
    ModelIdentity,
    ModelProduct,
    ModelSpec,
    ProductSource,
    ProductSpec,
    WorkflowCapabilities,
    WorkflowCapability,
)

BOOM_CIDER_MODEL_KEY = "cider"

# Order follows BOOM's applecider_postprocess CLASS_NAMES, not JSON key order.
CIDER_CLASS_NAMES = (
    "AGN-like",
    "Accreting WD Var",
    "Other Stellar Var",
    "TDE",
    "Ia-like SN",
    "Stripped Envelope SN",
    "H-rich CCSN",
    "Superluminous SN",
)

_STORED_OR_COMPUTED = (ProductSource.STORED, ProductSource.COMPUTED)

CIDER_FUSION_SPEC = ModelSpec(
    model_id="cider_mid",
    task="multiclass_classification",
    supported_surveys=("ZTF",),
    required_modalities=("photometry", "metadata", "image_triplet"),
    taxonomy_id="cider_8class_v1",
    class_names=CIDER_CLASS_NAMES,
    # PyTorch modes are planned and must be validated against the production export.
    inference_modes=("onnx_deterministic", "pytorch_deterministic", "pytorch_mc_dropout"),
    products=(
        # STORED raw probabilities are normalized stored alpha, not adjusted p.
        ProductSpec(ModelProduct.RAW_PROBABILITIES, _STORED_OR_COMPUTED),
        ProductSpec(ModelProduct.CALIBRATED_PROBABILITIES, (ProductSource.STORED,)),
        ProductSpec(ModelProduct.DIRICHLET_CONCENTRATIONS, _STORED_OR_COMPUTED),
        ProductSpec(ModelProduct.GEOMETRIC_EMBEDDINGS, _STORED_OR_COMPUTED),
        # The exported geometric embedding is not a verified final-affine input.
        ProductSpec(ModelProduct.PSEUDO_LABEL_GRADIENTS, _STORED_OR_COMPUTED),
        ProductSpec(ModelProduct.CLASS_CONDITIONAL_GRADIENTS, _STORED_OR_COMPUTED),
        ProductSpec(ModelProduct.COHERENT_PREDICTIVE_DRAWS, _STORED_OR_COMPUTED),
    ),
)

# Expected public artifact identity from the inspected BOOM LFS pointer.
# Do not use this as a resolved identity without verifying the deployed bytes
# and relevant preprocessing/derivation provenance. The PyTorch checkpoint
# and its equivalence to the export have not been established.
CIDER_EXPECTED_ONNX_IDENTITY = ModelIdentity(
    model_id=CIDER_FUSION_SPEC.model_id,
    model_version="prod8_mid",
    artifact_version="plus_embedding",
    artifact_id="6f8b8d8aea02e714942d793e7ae7b0fdc152f2fa0fb94170b7e682b37ed5f570",
)


def cider_fusion_discovery_context() -> CapabilityContext:
    """Return a conservative discovery context before providers are connected.

    Stored routes describe intended access to existing products or future caches;
    computed routes require validated inference/product providers. Neither is
    currently verified here. Missing initial/current reference populations are
    unknown, not empty. Later providers must supply actual runtime identities,
    authorized reference manifests, and validated workflow facts.
    """
    facts = tuple(
        CapabilityAvailability(
            capability=product.capability,
            source=source,
            state=AvailabilityState.UNVERIFIED,
            reason=IssueReason.PROVIDER_NOT_IMPLEMENTED,
        )
        for product in CIDER_FUSION_SPEC.products
        for source in product.sources
    )
    snapshot = ProductSpec(WorkflowCapability.CANDIDATE_SNAPSHOT, (ProductSource.PROVIDED,))
    return CapabilityContext(
        model=CIDER_FUSION_SPEC,
        survey="ZTF",
        workflow=WorkflowCapabilities((snapshot,)),
        availability=(
            *facts,
            CapabilityAvailability(
                capability=snapshot.capability,
                source=ProductSource.PROVIDED,
                state=AvailabilityState.UNVERIFIED,
                reason=IssueReason.PROVIDER_NOT_IMPLEMENTED,
            ),
        ),
    )
