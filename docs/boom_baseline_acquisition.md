# BOOM AppleCiDEr diagnostic baseline ranking

This is a read-only execution path for frozen retrieval
snapshots. It does not establish production acquisition readiness. It performs
no live API request, inference, training, oracle access, follow-up or mutation
of a campaign or broker. The input must already be authorized for local use.

```python
from al_pipeline.astronomy.boom.retrieval import RetrievalSnapshot
from al_pipeline.astronomy.boom.baseline_acquisition import rank_cider_diagnostic

snapshot = RetrievalSnapshot.load("/private/path/to/snapshot.json")
result = rank_cider_diagnostic(snapshot, policy="entropy", budget=5)
random = rank_cider_diagnostic(snapshot, policy="random", budget=5, seed=135)
result.save("/private/path/to/new_result.json")
```

The adapter builds the same ordered diagnostic population for every policy.
Random uses the core `RandomScorer` with an explicit PCG64 seed; entropy and
margin use `ClassificationPredictions(output_type="probabilities")` with raw
alpha-normalized probabilities, never operational probabilities. The existing
core `TopKSelector` and `ActiveLearningLoop.query()` perform selection. Scores
are uniform random priorities, entropy in nats, or negative top-two gap,
respectively; larger is higher priority. Ties preserve canonical object order.
Budgets must be positive and cannot exceed the number of diagnostic candidates.
The temporary pool's `unlabeled_ids` represents only selection eligibility,
not confirmed scientific label status. No use of `acquire()` is permitted.

The immutable result records both source IDs, population scope, model/taxonomy,
policy, budget, random seed and bit generator, NumPy version, actual preflight
report, selected ranks, candid, JD, raw predicted class, scores, unknown label
status and available latest-observed identity. The canonical JSON SHA-256
identifies a result; it is not a signature or permission proof. Keep snapshots
and result files outside Git. Record the RELAY commit separately when comparing
experiments across code revisions. The same numerical inputs can have different
snapshot/result IDs when full and targeted retrieval scopes differ.

`baseline_policy_registry()` marks only the three implemented integration paths
IMPLEMENTED, not VALIDATED; the default core registry stays unchanged. Actual
`baseline_preflight()` consumes the adapter capability context. `execute_validated_baseline()`
always fails closed until an authorized validated provider and execution path
are implemented. No readiness override is supplied. Exact artifact,
preprocessing and prediction-level provenance remain unverified. Diagnostic
ranking is not evidence of label availability or training eligibility. Live
execution requires explicit freshness handling: the latest observation is
unknown in targeted retrieval; never infer it from the latest prediction-bearing
alert. See `boom_cider_products.md` for live-execution prerequisites.

Independent population and numerical checks on live-derived snapshots support
bounded diagnostic use. They do not establish transactional consistency,
night-scale performance, or acquisition effectiveness. Larger-scale performance
of the existing core selector requires separate benchmarking.
