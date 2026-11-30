# Public ZTF alert retrieval

`al_pipeline.astronomy.boom.retrieval` collects a frozen local **retrieval snapshot**
using the existing authorized main API (`BoomClient.post`). It is not an
acquisition-ready object-level snapshot. Model validation, representative-alert
selection, label state, and capability assessment are separate steps.

## Contract

- Read-only `ZTF_alerts` requests always include `candidate.programid = 1`.
  A public alert alone is not proof of public authorization for every derived
  product or its inputs. The caller must have appropriate main API access.
- The scientific observation window is half-open, `[start_jd, end_jd)`.
  First collect all alert identities, including alerts without predictions.
- A response shorter than the configured limit exhausts the observed query.
  Saturated ranges are bisected. In a narrow range where all returned JDs
  agree, paginate that exact epoch by ascending candid and separately retrieve
  both remaining ranges. ZTF JDs are binary64 values; `nextafter` gives the
  first representable value strictly after the isolated epoch. A sufficiently
  narrow mixed-epoch interval falls back to keyset pagination over the range.
  A full page is never treated as proof of exhaustion.
- Fetch explicitly requested classification fields by exact candid in batches.
  Retain all alerts, including absent products and repeated object IDs. Reject
  missing, duplicate, unexpected, non-public or changed alert identities, as
  well as detected changes in enrichment-set ID or update timestamp.
- Server HTTP 408 during identity discovery may trigger subdivision. Other
  API errors, failed pagination, failed product retrieval, malformed responses,
  and exhausted request/alert/elapsed budgets fail without a returned snapshot,
  except for the narrowly bounded connection retry described below.
  The elapsed budget is checked between requests, not an interrupt for a
  running request. Configure the client's transport timeout separately.
- The default limits (500 identities, 100 product records per batch, 250
  requests, 50,000 accepted alerts, 5-second server query budget, 180-second
  elapsed budget) are provisional, not production performance claims.

## Persistence and limitations

`RetrievalSnapshot.alerts` is a candid-sorted tuple of immutable records. Raw
product JSON is retained; accessing `products` yields a new decoded mapping.
`save` writes a new owner-only JSON file on POSIX and refuses to overwrite it.
`load` checks the schema, stored fields, identity ordering, and SHA-256 digest.
The digest detects accidental changes, not malicious forgery or authorization.
Store artifacts outside Git; do not publish actual broker records without
permission. A file interrupted during writing may be incomplete and will not
pass loading. No secrets are included in the snapshot.

Retrieval is nontransactional. Completion means the observed bounded queries
were exhausted, not that all queries shared a point-in-time database view.
Timestamp comparison is best-effort and cannot detect all changes. Missing
update metadata is retained as unknown. The enrichment-set stamp does not
certify the artifact that generated the individual prediction; exact artifact,
preprocessing and derivation provenance remains unverified. This module does
not emit readiness or authorization attestations, nor create pending objects.
A later adapter must validate raw predictions and form a common object-level
population before acquisition. Model- or campaign-specific filtering is not
performed here. No BOOM server changes are needed for this module.

## Example

```python
from al_pipeline.astronomy.boom.client import BoomClient
from al_pipeline.astronomy.boom.retrieval import RetrievalConfig, collect_ztf_alerts

# Small interval; replace with an authorized observation window.
jd = 2461374.7991204
config = RetrievalConfig(jd - 15 / 86400, jd + 15 / 86400)
snapshot = collect_ztf_alerts(BoomClient(timeout_seconds=30), config)
print(len(snapshot.alerts), snapshot.object_count, snapshot.request_count)
# snapshot.save('/private/local/path/retrieval.json')
```

Unit tests use a fake main-API transport and require no credentials or services.
Live exhaustion, independent population comparison, and scaling measurements
are separate validation steps.

## Model-product population (Task 2A item 5)

`collect_ztf_alerts(client, config, population=CIDER_ALPHA_PRESENT)` adds the
server predicate `classifications.applecider_outputs.alpha: {$exists: true}`
to every discovery, pagination and exact-ID request. The default
`ALL_OBSERVED` preserves the original all-public-alert diagnostic scope.
Targeted retrieval requires `applecider_outputs` to be among the requested
product fields and rejects detected violations of the filter. Missing/null or
malformed concentrations are not silently interpreted as valid predictions;
field presence, rather than numerical eligibility, is the population predicate.

Targeted artifacts use schema v2 with an explicit population identifier. Full
population artifacts retain the exact v1 encoding and fingerprint so existing
saved snapshots remain usable. Counts and completeness are relative to the
retrieval predicate. Neither mode is a transactionally consistent read;
newly matching alerts between requests may not be detected. In targeted mode,
coverage relative to all observed objects and the latest alert outside the
predicate are unknown. A public program ID alone does not certify the public
visibility of every upstream inference input.

See `boom_cider_products.md` for the diagnostic interpretation boundary.


## Transport robustness (Task 2A item 7)

One connection-reset, connection-aborted or broken-pipe failure per **entire
collection** may be retried, using the identical read-only query after a
0.5-second delay. A retry counts against the existing request budget and must
fit the elapsed-time budget before it starts; the elapsed budget is checked
again on return. No per-page retry allowance is granted. Client-side timeouts,
HTTP 429/5xx, authentication failures, other network errors and malformed or
truncated responses are not retried automatically. A server HTTP 408 still
allows temporal subdivision during identity discovery only. A client-side
timeout does not establish that server work has stopped, so it does not trigger
subdivision or retries. Error messages distinguish failure categories without
exposing response bodies, URLs or credentials. Any unresolved failure prevents
return of a snapshot. No persisted configuration/schema changes are required;
request_count includes failed attempts. This is a conservative interim policy,
not a measured optimum or a guarantee of broker-side resource limits.

A 15-minute live retrieval initially failed with an undifferentiated transport
or decoding error. Subsequent direct probes and a repeat end-to-end retrieval
succeeded; the original failure's cause remains unknown. These tests simulate
failures and do not reproduce that specific event. Larger-scale rate limiting,
transport observability and scheduling remain future validation work.
