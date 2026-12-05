"""Loopback HTTP integration with the real frozen diagnostic runner."""
from copy import deepcopy
import hashlib
import json
from threading import Thread
from time import monotonic, sleep
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import uuid4

import pytest

from al_pipeline.astronomy.boom import execution
from al_pipeline.astronomy.boom.fixture_service import (
    END_JD, FIXTURE_ID, LIMITS, START_JD, FixtureService, Server, fixture_provider,
)
from al_pipeline.astronomy.boom.execution_contract import AcquisitionRequest

TOKEN = "fixture-test-only-" + "x"*32


def request(**updates):
    body = AcquisitionRequest("ZTF", "cider_mid", "prod8_mid", "cider_8class_v1",
                              START_JD, START_JD+1, "all_observed", "entropy", 2).to_dict()
    body.update(updates)
    return body


@pytest.fixture
def server(tmp_path):
    root = tmp_path / "artifacts"
    root.mkdir(mode=0o700)
    service = FixtureService(root)
    with Server(("127.0.0.1", 0), service, TOKEN) as http:
        thread = Thread(target=http.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{http.server_port}"

        def post(route, body, *, token=TOKEN, expected=200, raw=None):
            data = json.dumps(body).encode() if raw is None else raw
            req = Request(base + "/v1/" + route, data=data, headers={
                "Authorization": "Bearer " + token, "Content-Type": "application/json"})
            try:
                with urlopen(req, timeout=4) as response:
                    assert response.status == expected
                    return json.loads(response.read())
            except HTTPError as exc:
                assert exc.code == expected
                return json.loads(exc.read())

        try:
            yield post, root
        finally:
            http.shutdown()
            thread.join(timeout=3)


def start(post, body=None, seconds=10, **updates):
    validated = post("validate", {"request": request() if body is None else body})
    ident = {"run_id": "a"*64, "attempt_id": str(uuid4())}
    spec = {**ident, "request": validated["request"], "request_id": validated["request_id"],
            "fixture_id": FIXTURE_ID, "timeout_seconds": seconds, **updates}
    post("start", spec)
    return ident, spec


def wait(post, ident, phase, *, stopped=False):
    until = monotonic() + 6
    while monotonic() < until:
        status = post("status", ident)
        if status["phase"] == phase and (not stopped or status["stop_confirmed"]):
            return status
        if status["phase"] in ("failed", "canceled", "staged") and status["phase"] != phase:
            pytest.fail(f"Unexpected terminal state {status}")
        sleep(.02)
    pytest.fail(f"Did not reach {phase}: {status}")


def directory(root, ident):
    return root / (ident["run_id"] + "-" + ident["attempt_id"])


@pytest.mark.parametrize("policy,seed", [("entropy", None), ("margin", None), ("random", 135)])
@pytest.mark.parametrize("fresh", [False, True])
def test_exact_runner_freeze_before_scoring_and_artifact_verification(server, monkeypatch, policy, seed, fresh):
    post, root = server
    calls = []
    original = execution._rank_prepared_cider_diagnostic
    def score(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)
    monkeypatch.setattr(execution, "_rank_prepared_cider_diagnostic", score)
    body = request(policy=policy, seed=seed)
    if fresh:
        body["freshness_requirements"] = {"scope": "historical", "evaluation_jd": START_JD+1,
                                          "require_latest_observation": True}
    ident, spec = start(post, body)
    status = wait(post, ident, "frozen")
    frozen = status["frozen_input"]
    folder = directory(root, ident)
    assert not calls and not (folder / "result.json").exists()
    manifest_bytes = (folder / "evidence.json").read_bytes()
    assert hashlib.sha256(manifest_bytes).hexdigest() == frozen["evidence_sha256"]
    manifest = json.loads(manifest_bytes)
    for name, digest in manifest["files"].items():
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == digest
    wrong = deepcopy(frozen)
    wrong["candidate_preview_id"] = "0"*64
    assert post("authorize-scoring", {**ident, "frozen_input": wrong}, expected=409)["error"] == "freeze_not_accepted"
    assert not calls
    post("authorize-scoring", {**ident, "frozen_input": frozen})
    status = wait(post, ident, "staged", stopped=True)
    assert len(calls) == 1
    ref = status["result"]
    raw = (folder / "result.json").read_bytes()
    result = json.loads(raw)
    assert hashlib.sha256(raw).hexdigest() == ref["content_sha256"]
    assert ref["input"] == frozen
    assert result["request_id"] == spec["request_id"] == ref["request_id"]
    assert result["attempt"] == ident
    assert result["artifact_id"] == ref["artifact_id"]
    assert result["validated_acquisition"] is False
    assert result["population_counts"]["returned"] == 2
    assert all(row["identity"]["object_id"].startswith("SYNTHETIC_") for row in result["ranking"]["selected"])
    assert result["freshness_status"] == ("assessed_nontransactional" if fresh else "unassessed")
    req = AcquisitionRequest.from_dict(spec["request"])
    direct = execution.run_acquisition(req, provider=fixture_provider(req), limits=LIMITS)
    assert direct.scientific_id == ref["scientific_id"]
    assert json.loads(json.dumps(direct.to_dict()["ranking"])) == result["ranking"]
    post("release", ident)
    assert post("start", spec, expected=409)["error"] == "attempt_already_staged"


def test_cancel_frozen_and_repeated_start(server):
    post, root = server
    ident, spec = start(post)
    frozen = wait(post, ident, "frozen")["frozen_input"]
    assert post("start", spec)["frozen_input"] == frozen
    other = {**spec, "attempt_id": str(uuid4())}
    assert post("start", other, expected=409)["error"] == "service_busy"
    post("cancel", ident)
    status = wait(post, ident, "canceled", stopped=True)
    assert status["result"] is None
    assert not (directory(root, ident) / "result.json").exists()
    post("authorize-scoring", {**ident, "frozen_input": frozen}, expected=409)
    post("release", ident)


def test_cancel_during_scoring_does_not_confirm_stop_prematurely(server, monkeypatch):
    from threading import Event
    post, root = server
    entered, finish = Event(), Event()
    original = execution._rank_prepared_cider_diagnostic
    def score(*args, **kwargs):
        entered.set()
        assert finish.wait(4)
        return original(*args, **kwargs)
    monkeypatch.setattr(execution, "_rank_prepared_cider_diagnostic", score)
    ident, _ = start(post)
    frozen = wait(post, ident, "frozen")["frozen_input"]
    post("authorize-scoring", {**ident, "frozen_input": frozen})
    try:
        assert entered.wait(3)
        assert not post("cancel", ident)["stop_confirmed"]
        post("release", ident, expected=409)
    finally:
        finish.set()
    assert wait(post, ident, "canceled", stopped=True)["result"] is None
    assert not (directory(root, ident) / "result.json").exists()


def test_deadline_before_scoring(server):
    post, root = server
    ident, _ = start(post, seconds=1)
    assert wait(post, ident, "failed", stopped=True)["error"] == "deadline_exceeded"
    assert not (directory(root, ident) / "result.json").exists()


def test_insufficient_population_never_freezes_or_clips(server):
    post, root = server
    ident, _ = start(post, request(budget=4))
    status = wait(post, ident, "failed", stopped=True)
    assert status["error"] == "insufficient_candidates"
    assert status["frozen_input"] is None and status["result"] is None
    assert not (directory(root, ident) / "result.json").exists()


@pytest.mark.parametrize("updates,error", [({"execution_mode": "validated"}, "validated_unavailable"),
    ({"policy": "bald"}, "unsupported_policy"), ({"end_jd": END_JD+1}, "window_limit"),
    ({"budget": 11}, "budget_limit"), ({"seed": 1}, "invalid_seed"),
    ({"start_jd": START_JD-.1}, "fixture_scope_unavailable"),
    ({"provider": "https://bad.example"}, "invalid_request")])
def test_validation_rejects_unsupported_requests(server, updates, error):
    post, root = server
    assert post("validate", {"request": request(**updates)}, expected=400)["error"] == error
    assert list(root.iterdir()) == []


def test_protocol_authentication_and_malformed_messages(server):
    post, root = server
    assert post("validate", {"request": request()}, token="wrong", expected=401) == {"error": "unauthorized"}
    post("validate", {}, raw=b'{"request":{},"request":{}}', expected=400)
    post("validate", {}, raw=b' '*(64*1024+1), expected=413)
    ident = {"run_id": "../private", "attempt_id": str(uuid4())}
    post("status", ident, expected=400)
    assert list(root.iterdir()) == []


def test_cancel_staged_result_retracts_reference_but_keeps_immutable_bytes(server):
    post, root = server
    ident, _ = start(post)
    frozen = wait(post, ident, "frozen")["frozen_input"]
    post("authorize-scoring", {**ident, "frozen_input": frozen})
    wait(post, ident, "staged", stopped=True)
    path = directory(root, ident) / "result.json"
    raw = path.read_bytes()
    stopped = post("cancel", ident)
    assert stopped["phase"] == "canceled" and stopped["stop_confirmed"]
    assert stopped["result"] is None and path.read_bytes() == raw


def test_start_rejects_mismatched_hash_and_attempt(server):
    post, root = server
    validated = post("validate", {"request": request()})
    spec = {"run_id": "a"*64, "attempt_id": str(uuid4()), "request_id": "b"*64,
            "request": validated["request"], "fixture_id": FIXTURE_ID, "timeout_seconds": 10}
    post("start", spec, expected=400)
    spec["request_id"] = validated["request_id"]
    post("start", {**spec, "attempt_id": "../other"}, expected=400)
    post("start", {**spec, "fixture_id": "live"}, expected=400)
    post("start", {**spec, "timeout_seconds": 61}, expected=400)
    assert list(root.iterdir()) == []
