# Acquisition capability registry

The capability registry describes what an acquisition policy needs and what a
particular model, reference population and workflow can supply. It supports
policy discovery and input preflight without executing acquisition or retrieving
data. It is independent of astronomy and does not add runtime dependencies.

## Components

| Module | Responsibility |
| --- | --- |
| `al_pipeline.core.capabilities.types` | Immutable declarations, provider facts, provenance, requirements and reports |
| `al_pipeline.core.capabilities.policies` | Policy registry, scientific constraints and composition |
| `al_pipeline.core.capabilities.compatibility` | Compatibility assessment |
| `al_pipeline.astronomy.boom.capabilities` | BOOM ZTF AppleCiDEr fusion declaration and conservative discovery context |

The registry complements existing scoring, selection, pool, oracle and training
interfaces. It does not replace them or change existing numerical algorithms.

## Declarations and provider facts

`ModelSpec` describes a model's task, supported surveys, required modalities,
ordered class taxonomy, inference modes and products. `DatasetSpec` describes a
versioned dataset or reference population. `WorkflowCapabilities` describes the
surrounding workflow. Each advertises capabilities through `ProductSpec`, which
lists possible sources (`STORED`, `PROVIDED`, `COMPUTED`). An advertised route
is not evidence of an implemented or authorized provider.

`CapabilityAvailability` records a source-specific fact: `AVAILABLE`,
`COMPUTABLE`, `UNAVAILABLE` or `UNVERIFIED`. The latter two require a reason.
Available and computable facts must come from authorized, validated providers;
computable means a validated computation route, not a promise to implement one.

`ModelIdentity` and `ProductProvenance` record model and preprocessing identity,
representation and gradient semantics, taxonomy and class order, probability
convention, observation snapshot, reference dataset version, row-set identity
and stochastic draw identity where relevant. Populate only verified identifiers.
A canonical checkpoint identity can link validated exports of the same model;
otherwise the evaluator requires matching concrete artifact identity for
model-dependent products. A version name alone is insufficient.

Keep identity domains distinct: a geometric embedding need not be the input to
the final affine classifier layer. Gradient products require their own head-space
and gradient-definition identifiers. Raw categorical probabilities are distinct
from calibrated or prior-adjusted scores, and coherent stochastic predictions
are distinct from Dirichlet concentrations or independent per-object draws.

## Policy discovery

```python
from al_pipeline.core.capabilities import (
    PolicyScope,
    get_policy,
    list_policies,
    resolve_requirements,
)

policy = get_policy("bald")
initial = list_policies(scope=PolicyScope.INITIAL)
requirements = resolve_requirements("tailor_diversity")
```

The default registry contains the following initial policies. All require the
common candidate snapshot; this may enforce model eligibility even for random
selection, which itself requires no numerical model product.

| Policy ID | Candidate model products | Reference products |
| --- | --- | --- |
| `random` | None | None |
| `entropy`, `margin` | Raw probabilities | None |
| `entropy_balanced_explore` | Raw probabilities | Confirmed class counts |
| `entropy_diversity` | Raw probabilities, geometric embeddings | None |
| `core_set` | Geometric embeddings | Compatible nonempty reference embeddings |
| `badge` | Raw probabilities, pseudo-label gradients | None |
| `fisher_batch` | Raw probabilities, class-conditioned gradients | Reference probabilities and class-conditioned gradients |
| `similar_fl` | Pseudo-label gradients | None |
| `similar_flcg` | Pseudo-label gradients | Reference pseudo-label gradients |
| `similar_flqmi_rare` | Pseudo-label gradients | Reference pseudo-label gradients, confirmed labels, initial counts and nonempty rare query set |
| `bald` | Coherent predictive draws | None |
| `tailor_diversity`, `uniform_mixture` | Inherited from constituent policies | Inherited from constituent policies |

The two mixed policies use the canonical arms in `core.meta_acquisition.tailor`:
entropy-diversity, entropy-balanced exploration and Fisher-batch. TAILOR also
requires acquisition history, arm attribution, confirmed-label feedback,
controller state and campaign context. Uniform mixture does not require a
learned posterior. The declarations do not implement coordinated selection.

`batchbald` is conditional: coherent draws are necessary, but its integration
implementation must also be validated. A pointwise BALD ranking is not BatchBALD.
Other experimental policies are not registered in the default integration scope;
existing offline algorithms remain independently usable.

`PolicyScope` and `ImplementationStatus` are independent. The default registry
marks the integration execution paths as `PLANNED`, even where standalone
algorithms already exist. Use a separate `PolicyRegistry` to describe a validated
application's actual integration support. A custom registry resolves inherited
requirements deterministically and rejects duplicate IDs, missing constituents
and cyclic dependencies. It must not advertise unvalidated execution paths as
validated.

## Assessing compatibility

```python
from al_pipeline.astronomy.boom.capabilities import cider_fusion_discovery_context
from al_pipeline.core.capabilities import assess_compatibility, list_policies

context = cider_fusion_discovery_context()
for policy in list_policies():
    report = assess_compatibility(policy.policy_id, context)
    print(report.policy_id, report.status.value)
    for issue in report.issues:
        print(issue.reason.value, issue.capability, issue.detail)
```

The conservative AppleCiDEr context has no resolved runtime artifact, reference
manifest or validated provider. All its registered policies are currently
blocked. This is not a claim about the live broker's health or model deployment.
The expected ONNX hash is an artifact reference, not observed runtime identity.

| Status | Meaning |
| --- | --- |
| `READY` | Requirements and validation facts satisfy this assessment phase |
| `REQUIRES_COMPUTATION` | A compatible combination needs at least one validated computation route |
| `BLOCKED` | A prerequisite is unavailable, unverified, insufficient or not yet validated |
| `INCOMPATIBLE` | A known scientific/configuration incompatibility prevents satisfaction with the assessed options |

An assessment may contain several blocking or incompatibility reasons, including
known joint-product mismatches even if an unrelated requirement is missing.
Unknown routes must not be treated as proof that a compatible product can never
be supplied. The evaluator prefers compatible available products, then compatible
combinations requiring computation; it does not retrieve products or return an
execution plan. Future adapters must resolve actual sources and repeat preflight
after computation. Do not substitute a different algorithm on failure.

`AssessmentPhase.DISCOVERY` evaluates declared support and currently known facts.
`AssessmentPhase.PREFLIGHT` additionally requires an identified candidate
snapshot, count, positive budget within that count, and validated available
inputs. Available candidate products must cover the chosen snapshot completely.
Joint reference products must match row sets and counts in preflight where they
are consumed together. For confirmed reference products, unknown object counts
are not valid zero counts. Nonempty reference and rare-query requirements are
checked separately.

Preflight is a metadata assessment, not an independent numerical or authorization
check. `rows_validated`, `confirmed_reference` and `coherent_draws` are provider
attestations. Providers must establish actual array shape, values, order,
coverage, observation selection, membership, access rights and shared sampling
semantics. `READY` does not grant access, reserve candidates, resolve labels,
schedule follow-up or authorize retraining. Survey and modality identifiers must
also be reconciled with the actual input schemas by integrations.

## Dataset roles

Distinguish the original production training population, the current acquisition
reference population and the dataset for a future training run. These may overlap
but need not be identical. `CapabilityContext.dataset` is the current reference
population; `initial_dataset` supplies the initial reference counts for fixed
rare-class targets. The latter must be bound to the verified original training
population for the initial AppleCiDEr application. These fields are not a training
dataset manager. Keep held-out validation and test data separate.

A missing manifest or count is unknown, not an empty dataset. Model-dependent
reference products require compatible model, preprocessing and representation
provenance. Confirmed class counts do not become invalid merely because model
weights change. Providers must enforce authorized membership, confirmed label
semantics and fixed rare-target selection; the registry does not infer them from
catalog matches or predicted classes.

## Extending the registry

1. Define the model's actual task, ordered taxonomy (if applicable), input
   modalities and supported product routes in its adapter, outside the core.
2. Provide authorized runtime facts with relevant provenance. Leave unknown
   identities and unavailable products explicit.
3. Reuse existing policy requirements where scientifically appropriate. Add new
   capability types or constraints only when an actual acquisition requirement
   cannot be represented faithfully by existing contracts.
4. Validate numerical products, reference membership and source compatibility;
   expose validated integration status only after testing the execution path.
5. Run discovery and preflight, and add offline regression fixtures for missing
   data, stale products, invalid alignments and alternative sources.

There is no assumption about a fixed number of classes, astronomical survey,
model architecture or inference backend in the generic core. This does not imply
arbitrary models support all policies: each integration must validate its own
semantics and products.

## Testing

From the repository root in the development environment:

```bash
python -m pytest -q tests/core/capabilities tests/integration/test_boom_capabilities.py
python -m ruff check src/al_pipeline/core/capabilities tests/core/capabilities \
    src/al_pipeline/astronomy/boom/capabilities.py tests/integration/test_boom_capabilities.py
python -m pytest -q
```

The capability tests use synthetic metadata and no broker, private datasets,
model weights or GPU. They exercise generic contracts, policy composition,
compatibility decisions and the concrete adapter. They do not establish
production readiness. See [the testing guide](testing.md) for the distinction
between portable and historical research tests.
