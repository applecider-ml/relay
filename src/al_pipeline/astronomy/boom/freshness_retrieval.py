"""Bounded read-only BOOM provider for observation freshness diagnostics.

Only trusted caller-supplied clients/configuration are accepted. This does not
establish product-level authorization or enable validated acquisition.
"""
from __future__ import annotations

from dataclasses import replace
from time import monotonic

from .execution_contract import AcquisitionRequest
from .freshness import FreshnessRead, FreshnessRequirements, ObservationLookup
from .retrieval import (
    ALL_OBSERVED, QueryClient, RetrievalConfig, RetrievalError,
    _Collector, _source_url, _utc, collect_ztf_alerts,
)


class _ObservationCollector(_Collector):
    """Use existing bounded pagination/transport with an explicit object scope."""

    object_scope: tuple[str, ...] = ()

    def query(self, filters, projection, limit, *, sorted_ids=False):
        if not self.object_scope:
            raise RetrievalError("Observation lookup requires an explicit object scope.")
        rows = super().query({**filters, "objectId": {"$in": list(self.object_scope)}},
                             projection, limit, sorted_ids=sorted_ids)
        allowed = set(self.object_scope)
        if any(identity.object_id not in allowed for identity, _ in rows):
            raise RetrievalError("Observation lookup returned an unexpected object.")
        return rows


def collect_latest_observations(client: QueryClient, config: RetrievalConfig,
                                object_ids: tuple[str, ...], *, object_batch_size: int = 100,
                                ) -> ObservationLookup:
    """Read all authorized public alert identities for these objects, no alpha filter.

    Exhaust every scoped partition/page or raise. Only identities are retrieved and frozen;
    total row/request/elapsed bounds span all object chunks. No full history or
    unauthorized program is requested. This is not a transactional lookup.
    """
    if (type(object_batch_size) is not int or object_batch_size <= 0
            or not isinstance(object_ids, tuple)
            or any(not isinstance(obj, str) or not obj.strip() for obj in object_ids)
            or object_ids != tuple(sorted(set(object_ids)))):
        raise ValueError("Invalid object lookup scope or batch size.")
    broker_url = _source_url(client.base_url)
    started = _utc()
    collector = _ObservationCollector(client, config, (), ALL_OBSERVED)
    for start in range(0, len(object_ids), object_batch_size):
        collector.object_scope = object_ids[start:start + object_batch_size]
        collector.discover()
    identities = tuple(collector.identities[candid] for candid in sorted(collector.identities))
    return ObservationLookup(broker_url, config.start_jd, config.end_jd, object_ids,
                             identities, collector.requests, started, _utc())


class BoundedFreshnessReader:
    """Single-use reader with cumulative successful-read resource accounting.

    The configured request/row/elapsed limits cover all primary reads, observation
    lookups and reconciliation. Any transport error aborts the caller; never retry
    a failed collection here. Use only a separately authorized read-only client.
    """

    def __init__(self, client: QueryClient, request: AcquisitionRequest, *,
                 config: RetrievalConfig, max_lookup_window_days: float,
                 object_batch_size: int = 100):
        from .execution_contract import _finite_number

        requirements = FreshnessRequirements.from_request(request)
        if requirements is None:
            raise ValueError("Freshness requirements are necessary for this reader.")
        if (type(object_batch_size) is not int or object_batch_size <= 0
                or request.survey != "ZTF" or request.execution_mode != "diagnostic"
                or (config.start_jd, config.end_jd) != (request.start_jd, request.end_jd)
                or not _finite_number(max_lookup_window_days) or max_lookup_window_days <= 0
                or requirements.evaluation_jd - request.start_jd > max_lookup_window_days):
            raise ValueError("Unsupported or over-limit freshness retrieval scope.")
        self.client, self.request, self.config = client, request, config
        self.requirements, self.object_batch_size = requirements, object_batch_size
        self.requests = self.alerts = 0
        self.started = monotonic()
        self.failed = False

    def _remaining(self, *, end_jd: float) -> RetrievalConfig:
        remaining_time = self.config.max_elapsed_seconds - (monotonic() - self.started)
        remaining_requests = self.config.max_requests - self.requests
        remaining_alerts = self.config.max_alerts - self.alerts
        if self.failed or min(remaining_time, remaining_requests, remaining_alerts) <= 0:
            raise RetrievalError("Cumulative freshness retrieval budget exhausted.")
        return replace(self.config, end_jd=end_jd, max_requests=remaining_requests,
                       max_alerts=remaining_alerts, max_elapsed_seconds=remaining_time)

    def __call__(self) -> FreshnessRead:
        try:
            snapshot = collect_ztf_alerts(self.client, self._remaining(end_jd=self.request.end_jd),
                                          population=self.request.population)
            self.requests += snapshot.request_count
            self.alerts += len(snapshot.alerts)
            ids = tuple(sorted({a.identity.object_id for a in snapshot.alerts}))
            # Even an empty primary is a read, not evidence about the whole survey.
            lookup = collect_latest_observations(
                self.client, self._remaining(end_jd=self.requirements.evaluation_jd), ids,
                object_batch_size=self.object_batch_size,
            )
            self.requests += lookup.request_count
            self.alerts += lookup.observed_alert_count
            if monotonic() - self.started >= self.config.max_elapsed_seconds:
                raise RetrievalError("Cumulative freshness elapsed-time budget exhausted.")
            return FreshnessRead(snapshot, lookup)
        except Exception:
            self.failed = True
            raise
