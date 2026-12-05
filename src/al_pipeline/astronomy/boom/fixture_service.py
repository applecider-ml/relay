"""Private, single-slot, fixture-only HTTP execution boundary.

BOOM owns durable jobs, authorization and publication. This process only stages
synthetic diagnostic artifacts and pauses at the prepared-input boundary.
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, HTTPServer
import os
from pathlib import Path
import re
from threading import Event, Lock, Thread
from time import monotonic
from uuid import UUID

from .baseline_acquisition import BASELINE_POLICIES
from .capabilities import CIDER_CLASS_NAMES
from .execution import (
    ExecutionError, FrozenFreshnessProvider, FrozenSnapshotProvider, _check_request,
    run_acquisition,
)
from .execution_contract import (
    AcquisitionRequest, AttemptIdentity, ExecutionLimits, _read_json, canonical_json,
)
from .freshness import FreshnessRead, FreshnessRequirements, ObservationLookup
from .retrieval import (
    ALL_OBSERVED, AlertIdentity, RetrievalConfig, RetrievalSnapshot, RetrievedAlert,
)

FIXTURE_ID = "synthetic_ztf_v1"
START_JD = 2461374.5
END_JD = START_JD + 2
LIMITS = ExecutionLimits(2, 100, 50, 10)
MAX_BODY = 64 * 1024
MAX_TIMEOUT = 60
FIELDS = ("applecider_fusion", "applecider_outputs")
URL = "https://synthetic.example.test/api"
FAILURES = frozenset({"unsupported_configuration", "unsupported_model", "unsupported_policy",
                      "unsupported_population", "validated_unavailable", "context_unavailable",
                      "unknown_policy", "invalid_seed", "window_limit", "budget_limit",
                      "insufficient_candidates", "candidate_limit", "alert_limit",
                      "freshness_unknown", "freshness_inconsistent", "invalid_freshness_evidence"})


class ServiceError(Exception):
    def __init__(self, code: str, status: int = 400):
        super().__init__(code)
        self.code, self.status = code, status


def _fields(body, expected):
    if not isinstance(body, dict) or set(body) != set(expected):
        raise ServiceError("invalid_message")


def _digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _attempt(body):
    run_id, attempt_id = body.get("run_id"), body.get("attempt_id")
    if not _digest(run_id) or not isinstance(attempt_id, str):
        raise ServiceError("invalid_attempt")
    try:
        if str(UUID(attempt_id)) != attempt_id:
            raise ValueError
    except (ValueError, AttributeError):
        raise ServiceError("invalid_attempt") from None
    return AttemptIdentity(run_id, attempt_id)


def validate(request_body):
    """Use RELAY's validator; the Rust caller must not invent its own request hash."""
    try:
        request = AcquisitionRequest.from_dict(request_body)
        _check_request(request, LIMITS)
        if request.policy not in BASELINE_POLICIES:
            raise ServiceError("unsupported_policy")
        requirements = FreshnessRequirements.from_request(request)
        cutoff = request.end_jd if requirements is None else requirements.evaluation_jd
        if not START_JD <= request.start_jd < request.end_jd <= cutoff <= END_JD:
            raise ServiceError("fixture_scope_unavailable")
        # Keep the first cross-language wire contract within BSON i64 and u64 ranges.
        if request.seed is not None and request.seed > 2**63 - 1:
            raise ServiceError("invalid_seed")
        return request
    except ExecutionError as exc:
        raise ServiceError(exc.code if exc.code in FAILURES else "invalid_request") from None
    except (TypeError, ValueError, OverflowError):
        raise ServiceError("invalid_request") from None


def fixture_provider(request):
    """Fixed synthetic alert epochs; no real source IDs, network or credentials."""
    def row(candid, obj, offset, alpha):
        ident = AlertIdentity(candid, "SYNTHETIC_" + obj, START_JD + offset, 1, None, None)
        products = {} if alpha is None else {"applecider_outputs": {
            "model": "cider_mid", "model_version": "prod8_mid",
            "taxonomy_version": "cider_8class_v1",
            "alpha": dict(zip(CIDER_CLASS_NAMES, alpha)),
            "modalities_used": {"photometry": True, "metadata": True, "science_stamp": True,
                                "reference_stamp": True, "redshift": False},
            "n_detections_used": 2, "horizon_days": 100.0,
        }}
        return RetrievedAlert(ident, canonical_json(products))
    rows = (row(1, "A", .25, [1]*8), row(2, "A", .5, None),
            row(3, "B", .25, [30]+[1]*7), row(4, "C", .75, [10, 10]+[1]*6),
            row(5, "D", .75, None), row(6, "C", 1.0, None))
    eligible = tuple(a for a in rows if request.start_jd <= a.identity.jd < request.end_jd
                     and (request.population == ALL_OBSERVED or "applecider_outputs" in a.products))
    def snapshot(tag):
        return RetrievalSnapshot(RetrievalConfig(request.start_jd, request.end_jd), URL, FIELDS,
                                 tag+"-start", tag+"-end", 2, 1, 0, eligible, request.population)
    requirements = FreshnessRequirements.from_request(request)
    if requirements is None:
        return FrozenSnapshotProvider(snapshot("synthetic"))
    objects = tuple(sorted({a.identity.object_id for a in eligible}))
    observed = tuple(a.identity for a in rows if a.identity.object_id in objects
                     and request.start_jd <= a.identity.jd < requirements.evaluation_jd)
    def read(tag):
        return FreshnessRead(snapshot(tag), ObservationLookup(
            URL, request.start_jd, requirements.evaluation_jd, objects, observed,
            1 if objects else 0, tag+"-obs-start", tag+"-obs-end"))
    return FrozenFreshnessProvider(read("synthetic-first"), read("synthetic-second"))


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sync(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write(path, body):
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w",
                   encoding="utf-8") as handle:
        handle.write(canonical_json(body) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


class _Stopped(Exception):
    pass


class Attempt:
    def __init__(self, identity, request, directory, seconds):
        self.identity, self.request, self.directory = identity, request, directory
        self.deadline = monotonic() + seconds
        self.lock = Lock()
        self.cancelled, self.permission = Event(), Event()
        self.phase = "preparing"
        self.frozen_input = self.result = self.error = None
        self.thread = Thread(target=self._run, daemon=True)

    def _check(self):
        if self.cancelled.is_set() or monotonic() >= self.deadline:
            raise _Stopped

    def _run(self):
        try:
            self._check()
            provider = fixture_provider(self.request)

            def prepared(snapshot, preview, freshness):
                self._check()
                if isinstance(provider, FrozenFreshnessProvider):
                    provider.save(self.directory / "freshness")
                    names = ["freshness/first.json", "freshness/accepted.json", "freshness/manifest.json"]
                else:
                    snapshot.save(self.directory / "snapshot.json")
                    names = ["snapshot.json"]
                for name in names:
                    _sync(self.directory / name)
                if isinstance(provider, FrozenFreshnessProvider):
                    _sync(self.directory / "freshness")
                manifest = self.directory / "evidence.json"
                _write(manifest, {"schema_version": 1, "fixture_id": FIXTURE_ID,
                                  "request_id": self.request.request_id,
                                  "files": {name: _sha(self.directory / name) for name in names}})
                _sync(self.directory)
                frozen = {"retrieval_snapshot_id": snapshot.snapshot_id,
                          "candidate_preview_id": preview.snapshot_id,
                          "freshness_id": None if freshness is None else freshness.to_dict()["freshness_id"],
                          "evidence_sha256": _sha(manifest)}
                with self.lock:
                    self._check()
                    self.frozen_input = frozen
                    self.phase = "frozen"
                while not self.permission.wait(.05):
                    self._check()
                with self.lock:
                    self._check()
                    self.phase = "scoring"

            result = run_acquisition(self.request, provider=provider, limits=LIMITS,
                                     attempt=self.identity, on_prepared=prepared)
            self._check()
            body = result.to_dict()
            if (body["ranking"]["retrieval_snapshot_id"] != self.frozen_input["retrieval_snapshot_id"]
                    or body["ranking"]["candidate_preview_id"] != self.frozen_input["candidate_preview_id"]
                    or (None if result.freshness is None else result.freshness.to_dict()["freshness_id"])
                    != self.frozen_input["freshness_id"]):
                raise RuntimeError("prepared input mismatch")
            path = self.directory / "result.json"
            result.save(path)
            _sync(path)
            _sync(self.directory)
            reference = {"request_id": self.request.request_id, "attempt_id": self.identity.attempt_id,
                         "scientific_id": body["scientific_id"], "artifact_id": body["artifact_id"],
                         "content_sha256": _sha(path), "input": self.frozen_input}
            with self.lock:
                self._check()
                self.result = reference
                self.phase = "staged"
        except _Stopped:
            with self.lock:
                self.phase = "canceled" if self.cancelled.is_set() else "failed"
                self.error = None if self.cancelled.is_set() else "deadline_exceeded"
        except Exception as exc:
            with self.lock:
                self.phase = "canceled" if self.cancelled.is_set() else "failed"
                self.error = (None if self.cancelled.is_set() else
                              exc.code if isinstance(exc, ExecutionError) and exc.code in FAILURES
                              else "execution_failed")

    def status(self):
        with self.lock:
            return {"schema_version": 1, "fixture_id": FIXTURE_ID,
                    "run_id": self.identity.run_id, "attempt_id": self.identity.attempt_id,
                    "request_id": self.request.request_id, "phase": self.phase,
                    "frozen_input": self.frozen_input, "result": self.result, "error": self.error,
                    "stop_confirmed": not self.thread.is_alive()}

    def authorize(self, frozen_input):
        with self.lock:
            if (self.phase not in ("frozen", "scoring", "staged")
                    or frozen_input != self.frozen_input or self.cancelled.is_set()
                    or monotonic() >= self.deadline):
                raise ServiceError("freeze_not_accepted", 409)
            self.permission.set()

    def cancel(self):
        with self.lock:
            self.cancelled.set()
            # Never present a staged artifact as acceptable after a stop request.
            if self.phase == "staged":
                self.result = None
                self.phase = "canceled"


class FixtureService:
    def __init__(self, root):
        self.root = Path(root).resolve(strict=True)
        if not self.root.is_dir() or self.root.stat().st_mode & 0o077:
            raise ValueError("Artifact root must be an existing private directory (0700).")
        self.active = None
        self.lock = Lock()

    def dispatch(self, route, body):
        if route == "/v1/validate":
            _fields(body, {"request"})
            request = validate(body["request"])
            return {"schema_version": 1, "fixture_id": FIXTURE_ID,
                    "request_id": request.request_id, "request": request.to_dict()}
        with self.lock:
            if route == "/v1/start":
                _fields(body, {"run_id", "attempt_id", "request_id", "request", "fixture_id", "timeout_seconds"})
                identity = _attempt(body)
                request = validate(body["request"])
                seconds = body["timeout_seconds"]
                if (body["fixture_id"] != FIXTURE_ID or body["request_id"] != request.request_id
                        or type(seconds) is not int or not 1 <= seconds <= MAX_TIMEOUT):
                    raise ServiceError("invalid_execution_spec")
                if self.active is not None:
                    if self.active.identity == identity and self.active.request == request:
                        return self.active.status()
                    raise ServiceError("service_busy", 409)
                # No caller-controlled path segments, no overwrite or same-attempt restart.
                directory = self.root / (identity.run_id + "-" + identity.attempt_id)
                try:
                    directory.mkdir(mode=0o700)
                    _sync(self.root)
                except FileExistsError:
                    raise ServiceError("attempt_already_staged", 409) from None
                self.active = Attempt(identity, request, directory, seconds)
                self.active.thread.start()
                return self.active.status()
            if route not in ("/v1/status", "/v1/authorize-scoring", "/v1/cancel", "/v1/release"):
                raise ServiceError("not_found", 404)
            _fields(body, {"run_id", "attempt_id", "frozen_input"} if route == "/v1/authorize-scoring"
                    else {"run_id", "attempt_id"})
            identity = _attempt(body)
            active = self.active
            if active is None or active.identity != identity:
                raise ServiceError("attempt_not_found", 404)
            if route == "/v1/authorize-scoring":
                active.authorize(body["frozen_input"])
            elif route == "/v1/cancel":
                active.cancel()
            elif route == "/v1/release":
                if active.thread.is_alive():
                    raise ServiceError("attempt_not_stopped", 409)
                self.active = None
            return active.status()

    def stop(self):
        with self.lock:
            if self.active is not None:
                self.active.cancel()
                self.active.thread.join(timeout=2)


class Server(HTTPServer):
    def __init__(self, address, service, token):
        if address[0] != "127.0.0.1" or not isinstance(token, str) or len(token) < 32 or not token.isascii() or any(not 33 <= ord(c) <= 126 for c in token):
            raise ValueError("Loopback address and a private token of at least 32 ASCII characters required.")
        self.service, self.token = service, token
        super().__init__(address, Handler)

    def get_request(self):
        sock, addr = super().get_request()
        sock.settimeout(3)
        return sock, addr

    def server_close(self):
        self.service.stop()
        super().server_close()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_POST(self):
        try:
            supplied = self.headers.get("Authorization", "")
            if not hmac.compare_digest(supplied.encode("utf-8"), ("Bearer " + self.server.token).encode()):
                raise ServiceError("unauthorized", 401)
            if self.headers.get("Transfer-Encoding") is not None or len(self.headers.get_all("Content-Length", [])) != 1:
                raise ServiceError("invalid_message")
            length = int(self.headers["Content-Length"])
            if not 0 < length <= MAX_BODY:
                raise ServiceError("message_limit", 413)
            if self.headers.get_content_type() != "application/json":
                raise ServiceError("invalid_message")
            raw = self.rfile.read(length)
            if len(raw) != length:
                raise ServiceError("invalid_message")
            body = _read_json(raw.decode("utf-8"))
            result = self.server.service.dispatch(self.path, body)
            status = 200
        except ServiceError as exc:
            result, status = {"error": exc.code}, exc.status
        except (ValueError, TypeError, UnicodeError, RecursionError, OverflowError):
            result, status = {"error": "invalid_message"}, 400
        except Exception:
            result, status = {"error": "service_failed"}, 500
        payload = canonical_json(result).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(payload)
        except OSError:
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--artifact-root", type=Path, required=True)
    args = parser.parse_args()
    token = os.environ.get("RELAY_FIXTURE_SERVICE_TOKEN", "")
    with Server(("127.0.0.1", args.port), FixtureService(args.artifact_root), token) as server:
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
