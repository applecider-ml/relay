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
Nonempty filters and policy parameters remain rejected rather than silently
ignored. Nonempty freshness requirements use the explicitly defined contract
below. Both `all_observed` and
`cider_alpha_present` retrieval scopes remain explicitly distinct.

The runner verifies frozen alert identities, ordering, exact half-open JD
scope, product declarations and counts before preparing the existing
`CiderCandidatePreview`. The existing baseline numerical implementation is
reused, including raw alpha-normalized probabilities, stable ties and the
read-only `ActiveLearningLoop.query()` path. Selected identities, candid/JD,
indices, scores, ranks and counts are checked against the prepared preview.
The output remains diagnostic, with unknown label state. Without explicit
freshness requirements, freshness remains unassessed and the original
execution schema and ranking identity are preserved. Targeted alpha retrieval cannot establish a latest observation
outside the product-filtered population; full retrieval only establishes
latest observation within its collected scope.

The result wraps the existing `DiagnosticRanking` artifact rather than
changing its scoring semantics. Freshness requirements may change the eligible
prepared population and thus the ranking identity. `request_id` fingerprints the
canonical scientific request; `scientific_id` combines it with the existing
ranking fingerprint (and accepted freshness evidence when requested);
`artifact_id` includes the execution envelope, optional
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

## Explicit freshness and observed consistency

Freshness is a population eligibility condition, not a time-decay factor in a
policy score. The representative prediction remains the latest numerically and
semantically valid reported prediction within the requested half-open window,
using `(jd, candid)` as the deterministic ordering. Model artifact compatibility
and authorization remain separate, unverified gates.

The `freshness_requirements` request object accepts these fields:

| Field | Meaning |
| --- | --- |
| `scope` | `historical` or `operational` (required) |
| `evaluation_jd` | Absolute exclusive observation cutoff (required) |
| `max_observation_age_days` | Cutoff minus latest authorized observation JD; null means no maximum |
| `max_prediction_age_days` | Cutoff minus representative prediction observation JD; null means no maximum |
| `max_prediction_lag_days` | Latest authorized observation JD minus representative prediction JD; null means no maximum |
| `require_latest_observation` | Require exact latest candid/JD, false by default |

Thresholds are finite nonnegative days, inclusive at equality. All supplied
conditions must hold. No numerical threshold is chosen implicitly. Zero JD lag
alone permits equal-JD distinct candids; exact latest identity does not. A
nonempty request with scope and cutoff alone assesses the evidence without
age/lag exclusions. A historical cutoff must equal the eligibility window end;
an operational cutoff may be later, but never earlier. Later observations can
flag an in-window prediction as stale; they cannot enter that ranking. Neither
scope crops the underlying model input history. The caller must resolve an
absolute cutoff before collection. No real historical availability or ingestion
watermark is certified by an observation-time filter.

For freshness-required execution, the frozen provider must supply two separately
collected reads. Each contains the original complete retrieval population and an
independent, public-program ZTF identity lookup for every retrieved object,
without an alpha filter, over `[start_jd, evaluation_jd)`. For targeted retrieval
this makes nonprediction alerts visible; it does not establish coverage of
objects with no alpha anywhere in the retrieval population. For full retrieval,
the in-window identities for these objects must agree exactly with the primary
population. Every primary candid must be present in the independent lookup with
matching identity metadata. All primary product content and all looked-up
identities are compared across both reads. Changes in unselected candidates,
newly enriched membership, and same-candid product changes are therefore checked
before ranking. Even a matching pair is evidence of no detected inconsistency,
not an atomic database snapshot or proof of independent reads or producer lineage.

`reconcile_freshness()` allows one complete replacement pair on a detected
mismatch between otherwise collected reads (at most four logical reads). A
failed transport, failed original collection, malformed evidence or exhausted
resource budget is terminal; no additional retry is attempted by reconciliation.
The original collector's bounded transport behavior is unchanged. The optional
`BoundedFreshnessReader` reuses that collector with explicit object-ID chunks for
the identity-only lookup; the primary retrieval is unchanged. The supplied
`RetrievalConfig` bounds cumulative accepted alert rows, requests and elapsed
time across all reads and object chunks, not just each separate read. Saturated
partitions and pages are exhausted under those bounds or rejected. The existing
client timeout still bounds in-flight requests; elapsed checks do not interrupt
one already in progress. `ExecutionLimits.max_window_days` also bounds the
extended freshness window. No unrestricted endpoint or credentials are provided
by the request. The reader is for separately authorized diagnostic clients;
it is not a service, production permission grant or automatic live acquisition.

```python
from dataclasses import replace
from al_pipeline.astronomy.boom.execution_contract import canonical_json
from al_pipeline.astronomy.boom.execution import (
    FrozenFreshnessProvider, reconcile_freshness, run_acquisition,
)

# Example: explicit historical cutoff; numbers are illustrative only.
request = replace(request, freshness_requirements_json=canonical_json({
    "scope": "historical", "evaluation_jd": request.end_jd,
    "max_prediction_lag_days": 0.125,
}))
# `read` is trusted application code returning independently collected
# FreshnessRead objects. It may be a bounded reader or a synthetic test fixture.
provider = reconcile_freshness(request, read=read, limits=limits)
provider.save("/private/path/to/new_freshness_bundle")
result = run_acquisition(request, provider=provider, limits=limits)
# Replay from the same authorized bundle, never requery the broker.
replayed = run_acquisition(request, provider=FrozenFreshnessProvider.load(
    "/private/path/to/new_freshness_bundle"), limits=limits)
assert replayed.scientific_id == result.scientific_id
```

The accepted bundle stores both original primary snapshots and both lookup
identity sets with their collection metadata and content fingerprints. A
manifest is written last in an exclusive private directory; incomplete bundles
cannot be replayed. It is not crash-safe broker artifact publication. A new
collection or newly enriched observation requires a new frozen input; a replay
uses the stored cutoff and evidence, not the current time. Rejected pair IDs are
operational history, not accepted scientific inputs.

Assessed executions use envelope schema 2 and include explicit freshness rows
for all initially valid diagnostic candidates (not just the selected objects),
identity/product content hashes, ages, lag, exclusion reasons, lookup coverage
and accepted evidence identifiers. The original `latest_observed` field in the
baseline ranking keeps its original in-window semantics; the freshness report
provides the separately scoped observation identity. Unknown or inconsistent
required evidence blocks the run. A threshold violation excludes an object with
an explicit reason; requested k is never clipped, and insufficient candidates
return the freshness report with the structured rejection. No registry status is
promoted, and no new model products, labels, pending state or priorities are
published. The accepted report does not verify a trusted product revision;
`updated_at` and `enrichment_set` are alert metadata, not proof of prediction
regeneration. Shared product lineage and authorization must still be established
by the appropriate providers before validated acquisition.
