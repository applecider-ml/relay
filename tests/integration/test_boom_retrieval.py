"""Offline tests of the main-API ZTF retrieval boundary."""
from copy import deepcopy
from dataclasses import replace
import json
import math

import pytest

from al_pipeline.astronomy.boom.client import BoomAPIError
from al_pipeline.astronomy.boom.retrieval import (
    RetrievalConfig, RetrievalError, RetrievalSnapshot, collect_ztf_alerts,
)

JD = 2461374.7991204
SECOND = 1 / 86400


def alert(candid, jd=JD, *, obj=None, products=None, program=1):
    row = {
        "_id": candid, "objectId": obj or f"ZTF{candid}",
        "candidate": {"jd": jd, "programid": program},
        "updated_at": JD + 1, "enrichment_set": 9,
    }
    if products is not None:
        row["classifications"] = products
    return row


class FakeBoom:
    base_url = "https://example.test/api"

    def __init__(self, rows, hook=None):
        self.rows = rows
        self.hook = hook
        self.calls = []

    def post(self, endpoint, payload):
        assert endpoint == "/queries/find"
        assert payload["catalog_name"] == "ZTF_alerts"
        assert payload["filter"]["candidate.programid"] == 1
        assert payload["max_time_ms"] > 0
        self.calls.append(deepcopy(payload))
        filt = payload["filter"]
        results = []
        for row in self.rows:
            jd = row["candidate"]["jd"]
            if row["candidate"]["programid"] != 1:
                continue
            jf = filt.get("candidate.jd")
            if isinstance(jf, dict) and not jf["$gte"] <= jd < jf["$lt"]:
                continue
            if isinstance(jf, (float, int)) and jf != jd:
                continue
            ids = filt.get("_id", {})
            if "$gt" in ids and row["_id"] <= ids["$gt"]:
                continue
            if "$in" in ids and row["_id"] not in ids["$in"]:
                continue
            results.append(deepcopy(row))
        if payload.get("sort") == {"_id": 1}:
            results.sort(key=lambda r: r["_id"])
        results = results[:payload["limit"]]
        if not any(k.startswith("classifications.") for k in payload["projection"]):
            for row in results:
                row.pop("classifications", None)
        if self.hook:
            results = self.hook(payload, results)
        return {"data": results}


def config(**kwargs):
    return replace(RetrievalConfig(JD - 10*SECOND, JD + 10*SECOND,
                                  page_size=3, product_batch_size=2), **kwargs)


def test_dense_epoch_and_both_remaining_ranges():
    rows = [alert(i) for i in range(1, 11)] + [
        alert(11, JD - SECOND), alert(12, math.nextafter(JD, math.inf)),
        alert(13, JD + SECOND), alert(14, JD + 10*SECOND), alert(15, program=2),
    ]
    client = FakeBoom(list(reversed(rows[:10])) + rows[10:])
    snap = collect_ztf_alerts(client, config())
    assert [a.identity.candid for a in snap.alerts] == list(range(1, 14))
    assert snap.keyset_pages == 4
    assert snap.object_count == 13
    assert snap.request_count == len(client.calls)
    assert all(a.identity.program_id == 1 for a in snap.alerts)
    assert any(c["filter"].get("candidate.jd") == JD for c in client.calls)


def test_exact_multiple_requires_terminal_empty_page():
    client = FakeBoom([alert(i) for i in range(1, 7)])
    snap = collect_ztf_alerts(client, config())
    assert len(snap.alerts) == 6
    assert snap.keyset_pages == 3


def test_mixed_epochs_bisect_and_half_open_boundary():
    rows = [alert(1, JD-5*SECOND), alert(2, JD), alert(3, JD+5*SECOND),
            alert(4, JD+10*SECOND), alert(5, JD-10*SECOND)]
    snap = collect_ztf_alerts(FakeBoom(rows), config(dense_window_seconds=1))
    assert [a.identity.candid for a in snap.alerts] == [1, 2, 3, 5]
    assert snap.partition_count >= 2


def test_empty_snapshot():
    client = FakeBoom([])
    snap = collect_ztf_alerts(client, config())
    assert snap.alerts == () and snap.object_count == 0
    assert len(client.calls) == 1


def test_raw_missing_and_invalid_products_preserved_and_not_object_deduplicated():
    rows = [alert(1, obj="same", products={"applecider_outputs": {"alpha": {"x": -1}}}),
            alert(2, obj="same"), alert(3, products={"applecider_fusion": None})]
    snap = collect_ztf_alerts(FakeBoom(rows), config())
    assert len(snap.alerts) == 3 and snap.object_count == 2
    assert snap.alerts[0].products["applecider_outputs"]["alpha"]["x"] == -1
    assert snap.alerts[1].products == {}
    assert snap.alerts[2].products == {"applecider_fusion": None}
    value = snap.alerts[0].products
    value.clear()
    assert snap.alerts[0].products


def test_unknown_update_metadata_is_preserved():
    row = alert(1)
    del row["updated_at"], row["enrichment_set"]
    snap = collect_ztf_alerts(FakeBoom([row]), config())
    assert snap.alerts[0].identity.updated_at is None
    assert snap.alerts[0].identity.enrichment_set is None


def test_http_timeout_subdivision():
    def hook(payload, results):
        jf = payload["filter"].get("candidate.jd")
        if isinstance(jf, dict) and jf["$lt"] - jf["$gte"] > 15*SECOND:
            raise BoomAPIError("BOOM API returned HTTP 408: timed out")
        return results
    snap = collect_ztf_alerts(FakeBoom([alert(1), alert(2, JD-SECOND)], hook), config())
    assert len(snap.alerts) == 2
    assert snap.partition_count == 2


@pytest.mark.parametrize("change", ["missing", "extra", "updated", "enrichment", "object", "jd",
                                    "program", "duplicate", "bad_classifications"])
def test_exact_id_inconsistencies_fail(change):
    def hook(payload, results):
        if "$in" not in payload["filter"].get("_id", {}):
            return results
        if change == "missing":
            return []
        if change == "extra":
            return [alert(999)]
        if change == "duplicate":
            return [results[0], results[0]]
        if change == "updated":
            results[0]["updated_at"] += 1
        if change == "enrichment":
            results[0]["enrichment_set"] += 1
        if change == "object":
            results[0]["objectId"] = "changed"
        if change == "jd":
            results[0]["candidate"]["jd"] += SECOND
        if change == "program":
            results[0]["candidate"]["programid"] = 2
        if change == "bad_classifications":
            results[0]["classifications"] = "bad"
        return results
    with pytest.raises(RetrievalError):
        collect_ztf_alerts(FakeBoom([alert(1), alert(2)], hook), config())


@pytest.mark.parametrize("change", ["reverse", "duplicate", "stalled", "epoch"])
def test_bad_keyset_pages_fail(change):
    def hook(payload, results):
        if not payload.get("sort"):
            return results
        if change == "reverse":
            return list(reversed(results))
        if change == "duplicate":
            return [results[0]] * len(results)
        if change == "stalled" and "$gt" in payload["filter"].get("_id", {}):
            return [alert(1)]
        if change == "epoch":
            results[0]["candidate"]["jd"] += SECOND
        return results
    with pytest.raises(RetrievalError):
        collect_ztf_alerts(FakeBoom([alert(i) for i in range(1, 9)], hook), config())


@pytest.mark.parametrize("kwargs", [{"max_requests": 2}, {"max_alerts": 2}])
def test_budget_exhaustion_fails(kwargs):
    with pytest.raises(RetrievalError, match="budget exhausted"):
        collect_ztf_alerts(FakeBoom([alert(i) for i in range(1, 8)]), config(**kwargs))


def test_permission_error_is_not_retried():
    def hook(payload, results):
        raise BoomAPIError("BOOM API returned HTTP 401: secret error detail")
    client = FakeBoom([alert(1)], hook)
    with pytest.raises(RetrievalError, match="BOOM request failed") as exc:
        collect_ztf_alerts(client, config())
    assert "secret" not in str(exc.value)
    assert len(client.calls) == 1


def test_out_of_window_result_fails():
    def hook(payload, results):
        return [alert(1, JD+11*SECOND)]
    with pytest.raises(RetrievalError, match="outside"):
        collect_ztf_alerts(FakeBoom([], hook), config())


def test_persistence_fingerprint_and_exclusive_write(tmp_path):
    snap = collect_ztf_alerts(FakeBoom([alert(1), alert(2)]), config())
    path = tmp_path / "snapshot.json"
    snap.save(path)
    assert RetrievalSnapshot.load(path) == snap
    assert RetrievalSnapshot.load(path).snapshot_id == snap.snapshot_id
    with pytest.raises(FileExistsError):
        snap.save(path)
    body = json.loads(path.read_text())
    assert body["model_provenance"] == "unverified"
    assert body["consistency"] == "non_transactional_multi_request"
    body["alerts"][0]["identity"]["object_id"] = "tampered"
    path.write_text(json.dumps(body))
    with pytest.raises(ValueError, match="fingerprint"):
        RetrievalSnapshot.load(path)


@pytest.mark.parametrize("kwargs", [{"page_size": 0}, {"end_jd": JD-20*SECOND},
                                   {"max_elapsed_seconds": float("nan")}])
def test_bad_config(kwargs):
    with pytest.raises(ValueError):
        config(**kwargs)
