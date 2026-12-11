"""Object-level reference contracts, independent of astronomy."""
from dataclasses import FrozenInstanceError

import pytest

from al_pipeline.core.reference import HistoricalReference, ReferenceLabel, ReferencePopulation


def population(rows):
    return ReferencePopulation("example", "v1", "taxonomy", ("A", "B", "C"), tuple(rows))


def history():
    return HistoricalReference(population([ReferenceLabel("private-b", 1),
                                          ReferenceLabel("private-a", 0)]),
                               frozenset({"val"}), frozenset({"test"}))


def test_counts_order_and_identity():
    h = history()
    p = h.initial
    assert p.class_counts == (1, 1, 0)
    assert tuple(r.object_id for r in p.labels) == ("private-a", "private-b")
    assert p.row_set_id == population(reversed(p.labels)).row_set_id
    assert "private-a" not in repr(p)
    assert "private-a" not in repr(p.labels[0])
    with pytest.raises(FrozenInstanceError):
        p.version = "changed"


def test_current_is_explicit_and_immutable():
    h = history()
    assert h.current_from_supplied_labels(()) is h.initial
    with pytest.raises(TypeError):
        h.current_from_supplied_labels(None)
    rows = (ReferenceLabel("new1", 2), ReferenceLabel("new2", 2))
    current = h.current_from_supplied_labels(rows)
    assert current.class_counts == (1, 1, 2)
    assert current.version != h.initial.version
    assert current.row_set_id != h.initial.row_set_id
    assert current == h.current_from_supplied_labels(reversed(rows))
    assert h.initial.class_counts == (1, 1, 0)
    assert current.version != h.current_from_supplied_labels(
        (ReferenceLabel("new1", 1), rows[1])).version


@pytest.mark.parametrize("oid", ["private-a", "val", "test"])
def test_reject_historical_addition(oid):
    with pytest.raises(ValueError, match="overlaps"):
        history().current_from_supplied_labels([ReferenceLabel(oid, 0)])


@pytest.mark.parametrize("rows", [
    [ReferenceLabel("same", 0), ReferenceLabel("same", 0)],
    [ReferenceLabel("same", 0), ReferenceLabel("same", 1)],
    [ReferenceLabel("x", 3)],
])
def test_reject_invalid_membership(rows):
    with pytest.raises(ValueError):
        population(rows)


@pytest.mark.parametrize("oid,index", [("", 0), (" x", 0), ("x", True), ("x", -1), ("x", 1.0)])
def test_reject_invalid_label(oid, index):
    with pytest.raises(ValueError):
        ReferenceLabel(oid, index)


@pytest.mark.parametrize("val,test", [({"private-a"}, {"test"}), ({"val"}, {"val"}),
                                      (set(), {"test"})])
def test_reject_invalid_splits(val, test):
    with pytest.raises(ValueError):
        HistoricalReference(history().initial, val, test)


def test_empty_initial_rejected():
    with pytest.raises(ValueError, match="nonempty"):
        HistoricalReference(population([]), {"val"}, {"test"})
