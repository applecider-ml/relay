# Frozen diagnostic acquisition execution

The BOOM integration exposes a versioned scientific request and a bounded,
read-only runner for already frozen, authorized-for-local-use ZTF snapshots.
This is not a live acquisition API. It does not retrieve new alerts, run model
inference, acquire labels, mutate a campaign or publish follow-up priorities.
The current model adapter is AppleCiDEr fusion (`cider_mid`, `prod8_mid`,
`cider_8class_v1`); only random, entropy and margin diagnostic rankings are
implemented. The recorded model identities are reported product metadata, not
independently attested artifact or preprocessing identities.

```python
from al_pipeline.astronomy.boom.execution_contract import (
    AcquisitionRequest, ExecutionLimits,
)
from al_pipeline.astronomy.boom.execution import (
    FrozenSnapshotProvider, run_acquisition,
)
from al_pipeline.astronomy.boom.retrieval import RetrievalSnapshot

snapshot = RetrievalSnapshot.load("/private/path/to/snapshot.json")
request = AcquisitionRequest.from_dict({
    "schema_version": 1,
    "survey": "ZTF",
    "model_id": "cider_mid",
    "model_version": "prod8_mid",
    "taxonomy_id": "cider_8class_v1",
    "start_jd": snapshot.config.start_jd,
    "end_jd": snapshot.config.end_jd,
    "population": snapshot.population,
    "policy": "entropy",
    "budget": 5,
})
# Illustrative local limits, not broker production allocations.
limits = ExecutionLimits(max_window_days=1, max_alerts=1000,
                         max_candidates=500, max_budget=10)
result = run_acquisition(request, provider=FrozenSnapshotProvider(snapshot),
                         limits=limits)
result.save("/private/path/to/new_execution.json")
```

The request represents scientific intent, not authorization. Resource limits
and the provider are supplied separately by trusted calling code. The provider
interface is not a sandbox and should not be exposed as arbitrary user code in
an online service. A provider must deliver the exact requested frozen scope;
no population truncation or budget clipping is performed. The configured
limits in the example are illustrative and can reject a larger snapshot.

`AcquisitionRequest.to_dict()` and `from_dict()` provide the versioned JSON
contract; unknown fields, nonfinite values, invalid budgets and unsupported
schema versions are rejected. The default scientific unit is `object`, the
execution mode is `diagnostic`, and the default policy parameters, filters and
freshness requirements are empty objects. Random requires a nonnegative seed;
entropy and margin do not accept one. Campaign and programme identifiers are
reserved but rejected for execution until those features are implemented.
Nonempty filters, policy parameters and freshness requirements are likewise
rejected rather than silently ignored. Both `all_observed` and
`cider_alpha_present` retrieval scopes remain explicitly distinct.

The runner verifies frozen alert identities, ordering, exact half-open JD
scope, product declarations and counts before preparing the existing
`CiderCandidatePreview`. The existing baseline numerical implementation is
reused, including raw alpha-normalized probabilities, stable ties and the
read-only `ActiveLearningLoop.query()` path. Selected identities, candid/JD,
indices, scores, ranks and counts are checked against the prepared preview.
The output remains diagnostic, with unknown label state and unassessed
freshness. Targeted alpha retrieval cannot establish a latest observation
outside the product-filtered population; full retrieval only establishes
latest observation within its collected scope.

The result wraps the existing `DiagnosticRanking` artifact rather than
changing its identity or scoring semantics. `request_id` fingerprints the
canonical scientific request; `scientific_id` combines it with the existing
ranking fingerprint; `artifact_id` includes the execution envelope, optional
run/attempt correlation identifiers and timings. These are content
fingerprints, not permission proofs or signatures. Preserve the authorized
retrieval snapshot separately; the diagnostic preview can be reconstructed
using the same implementation. Record the exact RELAY source commit in the
execution environment in addition to the package and numerical versions.
`save()` creates a private local file exclusively; it does not implement a
broker publication transaction or crash-safe durable result acceptance.

Successful execution records actual counts, object exclusion counts and
alert-level issue counts. The latter are alert-level, not a histogram of
mutually exclusive object-level reasons. Stage durations use a monotonic
clock and cover request validation, frozen provider access, input validation,
candidate preparation, ranking preparation, the combined scoring/selection
call, ranking assembly and result validation. They do not measure broker
network retrieval, additional inference, queue wait, serialization/persistence,
cache behavior, CPU/GPU usage or oracle wait. Unmeasured stages are not
reported as zero. Scoring and selection are currently measured together
because they share the core query call. These measurements are instrumentation,
not production throughput benchmarks.

`ExecutionError.code` provides stable rejection categories. Known but
unsupported policies return an actual compatibility report when the frozen
snapshot can be prepared. This does not grant scientific or execution
readiness. Requests for validated execution are rejected before provider
access, and `execute_validated_baseline()` remains unchanged and fail-closed.
Real acquisition requires separate provider, authorization, freshness,
consistency, provenance and campaign-state validation.
