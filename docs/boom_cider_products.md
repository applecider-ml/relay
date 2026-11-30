# Stored AppleCiDEr products: diagnostic adapter

The supported ZTF model declaration is `cider_mid / prod8_mid / cider_8class_v1`.
The adapter reads a frozen retrieval snapshot, not the model weights. It
checks the reported model/taxonomy, exact eight named classes, finite positive
concentrations, finite total, modality flags, 100-day horizon and at least two
reported detections. These metadata checks are not independent evidence of
actual preprocessing. It never runs inference, reimplements BOOM's selection
gates, or treats missing predictions as confirmed unlabeled objects.

Raw categorical means are `alpha / sum(alpha)`, using the declaration's class
order. No softmax or calibration is applied. Operational probabilities are
stored separately as reported, with their own validation (finite values in
[0,1], complete class mapping, sum within 1e-6 of one). Missing or invalid
operational vectors do not exclude an otherwise valid raw prediction. OOD,
abstention and subtraction sign do not determine eligibility here. Raw input
products, including additional operational decisions, remain in the source
snapshot. No Dirichlet uncertainty is represented as a stochastic model draw.

```python
from al_pipeline.astronomy.boom.retrieval import RetrievalSnapshot
from al_pipeline.astronomy.boom.cider_products import build_cider_preview
from al_pipeline.core.capabilities import assess_compatibility

source = RetrievalSnapshot.load(path)
preview = build_cider_preview(source)
context = preview.capability_context(requested_budget=5)
report = assess_compatibility("entropy", context)
```

The preview contains the assessment of every retrieved alert, structured
rejection reasons, one numerically and semantically valid prediction per object
(latest JD then highest candid), and excluded object IDs. The ordered candidates
retain both the latest alert within the retrieval scope and, only for all-observed
snapshots, the latest observed alert within the requested window. Label status is
unknown. Its deterministic digest includes the source snapshot ID and actual
selected data; rebuilding from a persisted source with this adapter version
reproduces the diagnostic preview. Neither digest is an authorization proof.

## Provenance gate

Reported model/version/taxonomy and the alert-level enrichment stamp do not
establish the concrete artifact, preprocessing identity, derivation identity,
or that that artifact actually generated the stored prediction. The required deployment provenance is not
available through this adapter. The expected public LFS hash is not
used as verified provenance. The adapter therefore exposes UNVERIFIED runtime
facts with diagnostic distinct-object coverage; the actual runtime model identity
remains unset, and the candidate snapshot fact is also UNVERIFIED. The default
registry is unchanged and random, entropy and margin cannot pass preflight.
Even a future verified model artifact needs appropriate prediction-level
binding and authorized execution. No override flag or fabricated attestation
is supplied. A validated provenance provider and promotion to acquisition-ready
candidates remain explicit follow-on work when evidence is available. No scoring,
selection, follow-up or pool state changes occur in this adapter.

Targeted mode reduces the transferred population to alerts with a stored alpha
field. Its latest-in-scope alert is not necessarily the latest alert in BOOM,
and it cannot supply all-observed coverage statistics.

## Freshness requirements for live execution

Before interactive or periodic acquisition is enabled:

- Distinguish the latest observed, latest prediction-bearing and latest
  compatible alert identities within explicitly stated scopes.
- Do not infer observation freshness from targeted retrieval; a newer alert
  without a prediction may be outside the predicate or observation window.
- Introduce explicit, configurable observation and prediction freshness
  requirements, including a policy for unknown freshness.
- Refresh candidate information before each new acquisition snapshot.
- Regression-test newer alerts without predictions, delayed enrichment,
  re-enrichment and changes between consecutive acquisition runs.
- Preserve previously frozen snapshots without mutation.

These are prerequisites for live execution, not guarantees of the diagnostic
adapter. No age threshold is imposed by the current implementation.
