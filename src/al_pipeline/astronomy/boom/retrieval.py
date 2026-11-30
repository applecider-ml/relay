"""Bounded, read-only collection of public ZTF alerts from the main BOOM API.

This layer preserves alert products; it does not interpret models or certify
acquisition eligibility, artifact provenance, or transactional consistency.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
from http.client import HTTPException, IncompleteRead
import json
import math
import os
from pathlib import Path
import re
from time import monotonic, sleep
from typing import Any, Protocol
from urllib.error import URLError
from urllib.parse import urlsplit

from .client import BoomAPIError


class QueryClient(Protocol):
    base_url: str

    def post(self, endpoint: str, payload: Mapping[str, Any]) -> dict[str, Any]: ...


class RetrievalError(RuntimeError):
    """Collection was not completed; no usable snapshot was produced."""


class _QueryTimeout(RetrievalError):
    pass


# One retry per entire collection, never one per partition or page.
_RETRY_DELAY_SECONDS = 0.5
_RETRYABLE_CONNECTION_ERRORS = (ConnectionResetError, ConnectionAbortedError, BrokenPipeError)


def _transport_cause(exc: BaseException) -> BaseException:
    """Unwrap the existing BoomClient's URLError without exposing its message."""
    if isinstance(exc, BoomAPIError) and isinstance(exc.__cause__, URLError):
        exc = exc.__cause__
    if isinstance(exc, URLError) and isinstance(exc.reason, BaseException):
        return exc.reason
    return exc


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _finite(value: Any) -> bool:
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True, slots=True)
class RetrievalConfig:
    start_jd: float
    end_jd: float
    page_size: int = 500
    product_batch_size: int = 100
    max_requests: int = 250
    max_alerts: int = 50_000
    max_time_ms: int = 5_000
    max_elapsed_seconds: float = 180.0
    dense_window_seconds: float = 60.0
    min_partition_seconds: float = 1.0

    def __post_init__(self) -> None:
        if not (_finite(self.start_jd) and _finite(self.end_jd)
                and 0 < self.start_jd < self.end_jd):
            raise ValueError("Expected finite positive start_jd < end_jd.")
        for name in ("page_size", "product_batch_size", "max_requests",
                     "max_alerts", "max_time_ms"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        for name in ("max_elapsed_seconds", "dense_window_seconds", "min_partition_seconds"):
            value = getattr(self, name)
            if not _finite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive.")
        if self.dense_window_seconds < self.min_partition_seconds:
            raise ValueError("dense_window_seconds must be >= min_partition_seconds.")


_IDENTITY_PROJECTION = {
    "_id": 1, "objectId": 1, "candidate.jd": 1, "candidate.programid": 1,
    "updated_at": 1, "enrichment_set": 1,
}
CIDER_PRODUCT_FIELDS = ("applecider_outputs", "applecider_fusion")
ALL_OBSERVED = "all_observed"
CIDER_ALPHA_PRESENT = "cider_alpha_present"
_ALPHA_PATH = "classifications.applecider_outputs.alpha"


def _validate_population(population: str, fields: tuple[str, ...]) -> None:
    if population not in (ALL_OBSERVED, CIDER_ALPHA_PRESENT):
        raise ValueError("Unknown retrieval population.")
    if population == CIDER_ALPHA_PRESENT and "applecider_outputs" not in fields:
        raise ValueError("Targeted retrieval must retain applecider_outputs.")


def _has_alpha(products: Mapping[str, Any]) -> bool:
    outputs = products.get("applecider_outputs")
    return isinstance(outputs, Mapping) and "alpha" in outputs


@dataclass(frozen=True, slots=True)
class AlertIdentity:
    candid: int
    object_id: str
    jd: float
    program_id: int
    updated_at: float | None
    enrichment_set: int | None

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> AlertIdentity:
        candidate = row.get("candidate")
        if not isinstance(candidate, Mapping):
            raise RetrievalError("Missing candidate identity.")
        candid, object_id = row.get("_id"), row.get("objectId")
        jd, program = candidate.get("jd"), candidate.get("programid")
        updated, enrichment = row.get("updated_at"), row.get("enrichment_set")
        if (type(candid) is not int or candid <= 0 or not isinstance(object_id, str)
                or not object_id.strip() or not _finite(jd) or jd <= 0
                or type(program) is not int or program != 1):
            raise RetrievalError("Malformed or non-public alert identity.")
        if updated is not None and not _finite(updated):
            raise RetrievalError("Malformed alert update timestamp.")
        if enrichment is not None and (type(enrichment) is not int or enrichment <= 0):
            raise RetrievalError("Malformed enrichment-set identifier.")
        return cls(candid, object_id, float(jd), program,
                   None if updated is None else float(updated), enrichment)


@dataclass(frozen=True, slots=True)
class RetrievedAlert:
    identity: AlertIdentity
    # Canonical JSON is immutable; the property returns a fresh decoded value.
    products_json: str

    @property
    def products(self) -> dict[str, Any]:
        return json.loads(self.products_json)


def _source_url(url: str) -> str:
    parsed = urlsplit(url)
    if (parsed.scheme not in ("https", "http") or not parsed.hostname
            or parsed.username or parsed.password or parsed.query or parsed.fragment):
        raise ValueError("Broker URL must not contain credentials, query or fragment.")
    return url.rstrip("/")


@dataclass(frozen=True, slots=True)
class RetrievalSnapshot:
    """Frozen collected alert set, not an acquisition-ready candidate snapshot."""
    config: RetrievalConfig
    broker_url: str
    product_fields: tuple[str, ...]
    started_at: str
    finished_at: str
    request_count: int
    partition_count: int
    keyset_pages: int
    alerts: tuple[RetrievedAlert, ...]
    population: str = ALL_OBSERVED

    @property
    def object_count(self) -> int:
        return len({a.identity.object_id for a in self.alerts})

    def _body(self) -> dict[str, Any]:
        body = {
            "schema_version": 1,
            "kind": "boom_ztf_retrieval",
            "survey": "ZTF",
            "program_id": 1,
            "retrieval_complete": True,
            "consistency": "non_transactional_multi_request",
            "model_provenance": "unverified",
            "config": asdict(self.config),
            "broker_url": self.broker_url,
            "product_fields": list(self.product_fields),
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "request_count": self.request_count,
            "partition_count": self.partition_count,
            "keyset_pages": self.keyset_pages,
            "alerts": [{"identity": asdict(a.identity), "products": a.products}
                       for a in self.alerts],
        }
        # Preserve the exact v1 fingerprint for already saved full snapshots.
        if self.population != ALL_OBSERVED:
            body["schema_version"] = 2
            body["population"] = self.population
        return body

    @property
    def snapshot_id(self) -> str:
        return hashlib.sha256(_json(self._body()).encode()).hexdigest()

    def save(self, path: str | Path) -> None:
        """Write an exclusive, private local file; never overwrite a snapshot."""
        body = self._body()
        data = _json({**body, "snapshot_id": self.snapshot_id}) + "\n"
        path = Path(path)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(data)
        except BaseException:
            path.unlink(missing_ok=True)
            raise

    @classmethod
    def load(cls, path: str | Path) -> RetrievalSnapshot:
        """Reload and validate an artifact; its digest is not an access attestation."""
        body = json.loads(Path(path).read_text(encoding="utf-8"))
        claimed = body.pop("snapshot_id", None)
        if claimed != hashlib.sha256(_json(body).encode()).hexdigest():
            raise ValueError("Snapshot fingerprint mismatch.")
        if body.get("schema_version") not in (1, 2) or body.get("kind") != "boom_ztf_retrieval":
            raise ValueError("Unsupported retrieval snapshot schema.")
        config = RetrievalConfig(**body["config"])
        fields = _validate_fields(tuple(body["product_fields"]))
        population = body.get("population", ALL_OBSERVED)
        _validate_population(population, fields)
        records = []
        for entry in body["alerts"]:
            i = entry["identity"]
            identity = AlertIdentity.from_row({
                "_id": i["candid"], "objectId": i["object_id"],
                "candidate": {"jd": i["jd"], "programid": i["program_id"]},
                "updated_at": i["updated_at"], "enrichment_set": i["enrichment_set"],
            })
            _check_window(identity, config.start_jd, config.end_jd)
            products = entry["products"]
            if not isinstance(products, dict) or not set(products) <= set(fields):
                raise ValueError("Invalid stored product fields.")
            if population == CIDER_ALPHA_PRESENT and not _has_alpha(products):
                raise ValueError("Targeted snapshot contains an alert without alpha field.")
            records.append(RetrievedAlert(identity, _json(products)))
        ids = [r.identity.candid for r in records]
        if ids != sorted(set(ids)) or len(ids) > config.max_alerts:
            raise ValueError("Invalid snapshot alert ordering or count.")
        result = cls(config, _source_url(body["broker_url"]), fields,
                     body["started_at"], body["finished_at"], body["request_count"],
                     body["partition_count"], body["keyset_pages"], tuple(records), population)
        if result.snapshot_id != claimed:
            raise ValueError("Unexpected snapshot metadata.")
        return result


def _validate_fields(fields: tuple[str, ...]) -> tuple[str, ...]:
    if (not fields or len(set(fields)) != len(fields)
            or any(not isinstance(f, str) or not re.fullmatch(r"[a-zA-Z0-9_]+", f)
                   for f in fields)):
        raise ValueError("Product fields must be unique classification field names.")
    return tuple(sorted(fields))


def _check_window(i: AlertIdentity, lo: float, hi: float) -> None:
    if not lo <= i.jd < hi:
        raise RetrievalError("Alert outside requested observation window.")


class _Collector:
    def __init__(self, client: QueryClient, config: RetrievalConfig, fields: tuple[str, ...],
                 population: str):
        self.client, self.config, self.fields = client, config, fields
        self.population = population
        self.requests = self.partitions = self.pages = 0
        self.retry_used = False
        self.t0 = monotonic()
        self.identities: dict[int, AlertIdentity] = {}

    def query(self, filters: dict[str, Any], projection: dict[str, int], limit: int,
              *, sorted_ids: bool = False) -> list[tuple[AlertIdentity, dict[str, Any]]]:
        payload: dict[str, Any] = {
            "catalog_name": "ZTF_alerts", "filter": {**filters, "candidate.programid": 1},
            "projection": projection, "limit": limit, "max_time_ms": self.config.max_time_ms,
        }
        if self.population == CIDER_ALPHA_PRESENT:
            payload["filter"][_ALPHA_PATH] = {"$exists": True}
        if sorted_ids:
            payload["sort"] = {"_id": 1}
        response = self._post(payload)
        rows = response.get("data") if isinstance(response, dict) else None
        if not isinstance(rows, list) or len(rows) > limit:
            raise RetrievalError("Unexpected BOOM result shape or limit violation.")
        result = []
        seen = set()
        for row in rows:
            if not isinstance(row, dict):
                raise RetrievalError("Unexpected BOOM alert record.")
            identity = AlertIdentity.from_row(row)
            if identity.candid in seen:
                raise RetrievalError("Duplicate candid within a response.")
            seen.add(identity.candid)
            result.append((identity, row))
        return result

    def _check_elapsed(self) -> None:
        if monotonic() - self.t0 >= self.config.max_elapsed_seconds:
            raise RetrievalError("Elapsed-time budget exhausted; population incomplete.")

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        while True:
            if self.requests >= self.config.max_requests:
                raise RetrievalError("Request budget exhausted; population incomplete.")
            self._check_elapsed()
            self.requests += 1
            try:
                response = self.client.post("/queries/find", payload)
            except (BoomAPIError, OSError, ValueError, HTTPException) as exc:
                if isinstance(exc, BoomAPIError):
                    status = re.match(r"BOOM API returned HTTP (\d{3})\b", str(exc))
                    if status:
                        if status.group(1) == "408":
                            raise _QueryTimeout("BOOM query timed out (HTTP 408).") from None
                        raise RetrievalError(
                            f"BOOM request failed (HTTP {status.group(1)}); population incomplete."
                        ) from None
                cause = _transport_cause(exc)
                if isinstance(cause, TimeoutError):
                    # The server may still be working: don't multiply its load.
                    message = "BOOM client-side timeout; population incomplete."
                elif isinstance(cause, (json.JSONDecodeError, UnicodeError, ValueError)):
                    message = "BOOM response decoding failed; population incomplete."
                elif isinstance(cause, _RETRYABLE_CONNECTION_ERRORS):
                    message = "BOOM connection interrupted; population incomplete."
                    if not self.retry_used:
                        self.retry_used = True
                        if self.requests >= self.config.max_requests:
                            raise RetrievalError(
                                "Request budget exhausted before retry; population incomplete."
                            ) from None
                        if (monotonic() - self.t0 + _RETRY_DELAY_SECONDS
                                >= self.config.max_elapsed_seconds):
                            raise RetrievalError(
                                "Elapsed-time budget exhausted before retry; population incomplete."
                            ) from None
                        sleep(_RETRY_DELAY_SECONDS)
                        continue
                elif isinstance(cause, IncompleteRead):
                    message = "BOOM response truncated; population incomplete."
                elif isinstance(cause, HTTPException):
                    message = "BOOM HTTP protocol failure; population incomplete."
                elif isinstance(cause, (OSError, URLError)):
                    message = "BOOM network failure; population incomplete."
                else:
                    message = "BOOM request failed; population incomplete."
                raise RetrievalError(message) from None
            self._check_elapsed()
            return response

    def accept(self, identities: list[AlertIdentity]) -> None:
        for identity in identities:
            if identity.candid in self.identities:
                raise RetrievalError("Duplicate candid across completed partitions/pages.")
            if len(self.identities) >= self.config.max_alerts:
                raise RetrievalError("Alert budget exhausted; population incomplete.")
            self.identities[identity.candid] = identity

    def paginate(self, lo: float, hi: float, *, epoch: float | None = None) -> None:
        cursor = None
        while True:
            filters: dict[str, Any] = {
                "candidate.jd": epoch if epoch is not None else {"$gte": lo, "$lt": hi},
            }
            if cursor is not None:
                filters["_id"] = {"$gt": cursor}
            rows = self.query(filters, _IDENTITY_PROJECTION, self.config.page_size,
                              sorted_ids=True)
            self.pages += 1
            ids = [i.candid for i, _ in rows]
            if ids != sorted(ids) or (cursor is not None and any(i <= cursor for i in ids)):
                raise RetrievalError("Invalid keyset ordering or cursor progression.")
            for i, _ in rows:
                _check_window(i, lo, hi)
                if epoch is not None and i.jd != epoch:
                    raise RetrievalError("Unexpected observation epoch.")
            self.accept([i for i, _ in rows])
            if len(rows) < self.config.page_size:
                self.partitions += 1
                return
            cursor = ids[-1]

    def discover(self) -> None:
        config = self.config
        pending = [(config.start_jd, config.end_jd)]
        while pending:
            lo, hi = pending.pop()
            width = (hi - lo) * 86400
            try:
                rows = self.query({"candidate.jd": {"$gte": lo, "$lt": hi}},
                                  _IDENTITY_PROJECTION, config.page_size)
            except _QueryTimeout:
                rows = None
            if rows is not None:
                identities = [i for i, _ in rows]
                for i in identities:
                    _check_window(i, lo, hi)
                if len(rows) < config.page_size:
                    self.accept(identities)
                    self.partitions += 1
                    continue
                epochs = {i.jd for i in identities}
                if width <= config.dense_window_seconds and len(epochs) == 1:
                    # ZTF JD is a binary64 value. Cover the exact epoch AND both
                    # remaining ranges, even if all sampled rows share one epoch.
                    epoch = next(iter(epochs))
                    self.paginate(lo, hi, epoch=epoch)
                    after = math.nextafter(epoch, math.inf)
                    if after < hi:
                        pending.append((after, hi))
                    if lo < epoch:
                        pending.append((lo, epoch))
                    continue
            mid = lo + (hi - lo) / 2
            if width > 2 * config.min_partition_seconds and lo < mid < hi:
                pending.extend([(mid, hi), (lo, mid)])
            else:
                self.paginate(lo, hi)

    def products(self) -> tuple[RetrievedAlert, ...]:
        ids = sorted(self.identities)
        projection = {**_IDENTITY_PROJECTION,
                      **{f"classifications.{f}": 1 for f in self.fields}}
        result = []
        for start in range(0, len(ids), self.config.product_batch_size):
            batch = ids[start:start + self.config.product_batch_size]
            rows = self.query({"_id": {"$in": batch}}, projection, len(batch))
            if {i.candid for i, _ in rows} != set(batch):
                raise RetrievalError("Missing or unexpected exact-ID product records.")
            for i, row in rows:
                if i != self.identities[i.candid]:
                    raise RetrievalError("Alert identity or enrichment metadata changed during retrieval.")
                products = row.get("classifications")
                if products is None:
                    products = {}
                if not isinstance(products, dict):
                    raise RetrievalError("Unexpected classifications container.")
                if self.population == CIDER_ALPHA_PRESENT and not _has_alpha(products):
                    raise RetrievalError("Targeted product membership changed or filter violated.")
                try:
                    raw = _json({f: products[f] for f in self.fields if f in products})
                except (TypeError, ValueError):
                    raise RetrievalError("Stored product is not finite JSON.") from None
                result.append(RetrievedAlert(i, raw))
        return tuple(sorted(result, key=lambda r: r.identity.candid))


def collect_ztf_alerts(client: QueryClient, config: RetrievalConfig, *,
                       product_fields: tuple[str, ...] = CIDER_PRODUCT_FIELDS,
                       population: str = ALL_OBSERVED) -> RetrievalSnapshot:
    """Collect all observed public alerts, or only alerts with a stored alpha field.

    Completion means bounded queries exhausted their observed result sets, not
    point-in-time database consistency. Any detected inconsistency fails closed.
    """
    fields = _validate_fields(product_fields)
    _validate_population(population, fields)
    url = _source_url(client.base_url)
    started = _utc()
    collector = _Collector(client, config, fields, population)
    collector.discover()
    records = collector.products()
    return RetrievalSnapshot(config, url, fields, started, _utc(), collector.requests,
                             collector.partitions, collector.pages, records, population)
