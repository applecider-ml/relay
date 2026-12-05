"""Observation freshness and optimistic read consistency for diagnostic acquisition.

The observation cutoff is not a database transaction or historical availability
watermark. Content hashes describe observed bytes, not trusted model lineage.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

from .execution_contract import AcquisitionRequest, _finite_number, _read_json, fingerprint

if TYPE_CHECKING:
    from .cider_products import CiderCandidatePreview
    from .retrieval import AlertIdentity, RetrievalSnapshot


@dataclass(frozen=True, slots=True)
class FreshnessRequirements:
    scope: str
    evaluation_jd: float
    max_observation_age_days: float | None = None
    max_prediction_age_days: float | None = None
    max_prediction_lag_days: float | None = None
    require_latest_observation: bool = False

    @classmethod
    def from_request(cls, request: AcquisitionRequest) -> FreshnessRequirements | None:
        body = _read_json(request.freshness_requirements_json)
        if not body:
            return None
        try:
            result = cls(**body)
        except TypeError:
            raise ValueError("Unknown or missing freshness requirement.") from None
        if result.scope not in ("historical", "operational"):
            raise ValueError("Unknown freshness scope.")
        if (not _finite_number(result.evaluation_jd)
                or result.evaluation_jd < request.end_jd
                or (result.scope == "historical" and result.evaluation_jd != request.end_jd)):
            raise ValueError("Invalid exclusive freshness cutoff.")
        if type(result.require_latest_observation) is not bool:
            raise ValueError("Latest-observation requirement must be Boolean.")
        for name in ("max_observation_age_days", "max_prediction_age_days", "max_prediction_lag_days"):
            value = getattr(result, name)
            if value is not None and (not _finite_number(value) or value < 0):
                raise ValueError("Freshness thresholds must be finite nonnegative days or null.")
        return result

    def reasons(self, *, observation_age: float, prediction_age: float, lag: float,
                latest_match: bool) -> tuple[str, ...]:
        reasons = []
        for value, maximum, reason in (
            (observation_age, self.max_observation_age_days, "observation_too_old"),
            (prediction_age, self.max_prediction_age_days, "prediction_too_old"),
            (lag, self.max_prediction_lag_days, "prediction_lag_exceeded"),
        ):
            if maximum is not None and value > maximum:
                reasons.append(reason)
        if self.require_latest_observation and not latest_match:
            reasons.append("not_latest_observation")
        return tuple(reasons)


@dataclass(frozen=True, slots=True)
class ObservationLookup:
    """Exhausted, unfiltered-by-product lookup of authorized ZTF alert identities.

    Latest means maximum (JD, candid), only in the declared half-open scope.
    Completeness is a trusted provider assertion, not proved by the digest.
    """

    broker_url: str
    start_jd: float
    end_jd: float
    object_ids: tuple[str, ...]
    identities: tuple[AlertIdentity, ...]
    request_count: int
    started_at: str
    finished_at: str

    @property
    def observed_alert_count(self) -> int:
        return len(self.identities)

    @property
    def latest(self) -> tuple[AlertIdentity, ...]:
        rows: dict[str, AlertIdentity] = {}
        for identity in self.identities:
            old = rows.get(identity.object_id)
            if old is None or _key(identity) > _key(old):
                rows[identity.object_id] = identity
        return tuple(rows[obj] for obj in sorted(rows))

    @property
    def lookup_id(self) -> str:
        return fingerprint({"schema_version": 1, "kind": "ztf_public_observation_lookup",
                            "survey": "ZTF", "program_id": 1, **asdict(self)})


@dataclass(frozen=True, slots=True)
class FreshnessRead:
    snapshot: RetrievalSnapshot
    observations: ObservationLookup

    @property
    def read_id(self) -> str:
        return fingerprint({"retrieval_snapshot_id": self.snapshot.snapshot_id,
                            "observation_lookup_id": self.observations.lookup_id})


class FreshnessConflict(RuntimeError):
    """A read disagrees with another read or with its observation lookup."""


def _key(identity: AlertIdentity) -> tuple[float, int]:
    return identity.jd, identity.candid


def validate_lookup(request: AcquisitionRequest, requirements: FreshnessRequirements,
                    read: FreshnessRead, *, max_alerts: int) -> None:
    from .retrieval import ALL_OBSERVED, AlertIdentity, _source_url

    snapshot, lookup = read.snapshot, read.observations
    if not isinstance(lookup, ObservationLookup):
        raise ValueError("Missing observation lookup evidence.")
    if (lookup.broker_url != snapshot.broker_url or _source_url(lookup.broker_url) != lookup.broker_url
            or lookup.start_jd != request.start_jd or lookup.end_jd != requirements.evaluation_jd):
        raise ValueError("Observation lookup scope differs from the request.")
    objects = tuple(sorted({a.identity.object_id for a in snapshot.alerts}))
    allowed_objects = set(objects)
    if (not isinstance(lookup.object_ids, tuple) or lookup.object_ids != objects
            or not isinstance(lookup.identities, tuple)
            or len(lookup.identities) > max_alerts
            or type(lookup.request_count) is not int or lookup.request_count < 0
            or (objects and lookup.request_count == 0)
            or not isinstance(lookup.started_at, str) or not lookup.started_at
            or not isinstance(lookup.finished_at, str) or not lookup.finished_at):
        raise ValueError("Invalid or over-limit observation lookup declaration.")
    primary = {a.identity.candid: a.identity for a in snapshot.alerts}
    found: dict[int, AlertIdentity] = {}
    previous = 0
    for identity in lookup.identities:
        if not isinstance(identity, AlertIdentity):
            raise ValueError("Malformed observation identity.")
        checked = AlertIdentity.from_row({
            "_id": identity.candid, "objectId": identity.object_id,
            "candidate": {"jd": identity.jd, "programid": identity.program_id},
            "updated_at": identity.updated_at, "enrichment_set": identity.enrichment_set,
        })
        if (checked != identity or not lookup.start_jd <= identity.jd < lookup.end_jd
                or identity.candid <= previous or identity.object_id not in allowed_objects):
            raise ValueError("Unexpected, unordered or duplicate observation identity.")
        previous = identity.candid
        found[identity.candid] = identity
    # The independent unfiltered lookup must include every primary observation
    # with exactly the same identity metadata, not merely its object's latest.
    if any(found.get(candid) != identity for candid, identity in primary.items()):
        raise FreshnessConflict("Primary observation missing or changed in independent lookup.")
    if snapshot.population == ALL_OBSERVED and {
        candid for candid, identity in found.items() if identity.jd < request.end_jd
    } != set(primary):
        raise FreshnessConflict("Full-population membership changed during observation lookup.")


def _primary_content(snapshot: RetrievalSnapshot) -> str:
    return fingerprint({"scope": [snapshot.config.start_jd, snapshot.config.end_jd],
                        "broker_url": snapshot.broker_url, "population": snapshot.population,
                        "fields": snapshot.product_fields,
                        "rows": [(asdict(a.identity), a.products) for a in snapshot.alerts]})


def compare_reads(first: FreshnessRead, second: FreshnessRead) -> None:
    """Compare all primary membership/products and independently looked-up identities."""
    if _primary_content(first.snapshot) != _primary_content(second.snapshot):
        raise FreshnessConflict("Primary membership, identity or product content changed.")
    if first.observations.identities != second.observations.identities:
        raise FreshnessConflict("Authorized observation membership or identity changed.")


@dataclass(frozen=True, slots=True)
class CandidateFreshness:
    object_id: str
    prediction: AlertIdentity
    latest_observation: AlertIdentity
    observation_age_days: float
    prediction_age_days: float
    prediction_lag_days: float
    latest_match: bool
    prediction_content_sha256: str
    exclusion_reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class FreshnessReport:
    requirements: FreshnessRequirements
    first_read_id: str
    accepted_read_id: str
    first_snapshot_id: str
    accepted_snapshot_id: str
    first_lookup_id: str
    accepted_lookup_id: str
    lookup_object_count: int
    lookup_alert_count: int
    lookup_request_count: int
    rows: tuple[CandidateFreshness, ...]
    rejected_pair_ids: tuple[tuple[str, str], ...] = ()

    def to_dict(self) -> dict:
        body = {"schema_version": 1, "consistency": "no_detected_change_nontransactional",
                "historical_availability_verified": False, "product_revision_provenance": "unverified",
                "authorization_verified_by_report": False, "survey": "ZTF", "program_id": 1,
                "eligible_candidate_count": sum(not row.exclusion_reasons for row in self.rows),
                "excluded_candidate_count": sum(bool(row.exclusion_reasons) for row in self.rows),
                **asdict(self)}
        # Rejected attempts are operational history, not accepted scientific inputs.
        scientific = {key: value for key, value in body.items() if key != "rejected_pair_ids"}
        return {**body, "freshness_id": fingerprint(scientific)}


def assess_freshness(requirements: FreshnessRequirements, first: FreshnessRead,
                     accepted: FreshnessRead, preview: CiderCandidatePreview,
                     *, rejected_pair_ids: tuple[tuple[str, str], ...] = ()) -> FreshnessReport:
    latest = {i.object_id: i for i in accepted.observations.latest}
    products = {a.identity.candid: a.products for a in accepted.snapshot.alerts}
    rows = []
    for candidate in preview.candidates:
        prediction = candidate.prediction.identity
        observed = latest[prediction.object_id]
        age = requirements.evaluation_jd - observed.jd
        prediction_age = requirements.evaluation_jd - prediction.jd
        lag = observed.jd - prediction.jd
        match = (observed.candid, observed.jd) == (prediction.candid, prediction.jd)
        rows.append(CandidateFreshness(
            prediction.object_id, prediction, observed, age, prediction_age, lag, match,
            fingerprint(products[prediction.candid]),
            requirements.reasons(observation_age=age, prediction_age=prediction_age,
                                 lag=lag, latest_match=match),
        ))
    return FreshnessReport(requirements, first.read_id, accepted.read_id, first.snapshot.snapshot_id,
                           accepted.snapshot.snapshot_id, first.observations.lookup_id,
                           accepted.observations.lookup_id, len(accepted.observations.object_ids),
                           accepted.observations.observed_alert_count,
                           accepted.observations.request_count, tuple(rows), rejected_pair_ids)
