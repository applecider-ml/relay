"""Model-independent embedding alignment tests."""
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from al_pipeline.core.embeddings import (
    AlignedEmbeddings, EmbeddingRow, ObservationKey, align_embedding_rows,
)


A = ObservationKey("A", "epoch-1")
B = ObservationKey("B", "epoch-2")
RA = EmbeddingRow(A, (1.0, 0.0))
RB = EmbeddingRow(B, (0.0, 1.0))


def test_exact_coverage_and_reorder():
    batch = align_embedding_rows((A, B), (RB, RA), dimension=2, unit_normalized=True)
    assert batch.keys == (A, B)
    np.testing.assert_array_equal(batch.as_matrix(), np.eye(2))
    assert batch.unit_normalized


def test_immutable_values_and_fresh_matrix():
    source = np.array([1.0, 2.0])
    row = EmbeddingRow(A, source)
    source[:] = 0
    batch = align_embedding_rows((A,), (row,), dimension=2)
    matrix = batch.as_matrix()
    matrix[:] = 0
    assert row.values == (1., 2.)
    assert batch.as_matrix()[0, 0] == 1
    with pytest.raises(FrozenInstanceError):
        row.values = (0., 1.)
    assert "epoch-1" not in repr(row)
    assert "epoch-1" not in repr(batch)


@pytest.mark.parametrize("value", [(0, 0), (), (1, float("nan")), (float("inf"), 1),
                                   (1, True), ("1", 2), (1+1j, 2), (10**400, 1)])
def test_invalid_vectors(value):
    with pytest.raises(ValueError):
        EmbeddingRow(A, value)


@pytest.mark.parametrize("keys", [(), (A, A), (A, ObservationKey("A", "epoch-2"))])
def test_invalid_requested_coverage(keys):
    with pytest.raises(ValueError):
        align_embedding_rows(keys, (RA,), dimension=2)


@pytest.mark.parametrize("rows,reason", [
    ((RA,), "Incomplete"),
    ((RA, RA, RB), "Duplicate"),
    ((RA, RB, EmbeddingRow(ObservationKey("C", "epoch-1"), (1, 0))), "Unexpected"),
    ((RA, EmbeddingRow(ObservationKey("B", "epoch-3"), (1, 0))), "observation mismatch"),
])
def test_incomplete_or_wrong_rows(rows, reason):
    with pytest.raises(ValueError, match=reason):
        align_embedding_rows((A, B), rows, dimension=2)


def test_wrong_dimension_and_norm_fail_without_repair():
    row = EmbeddingRow(A, (3, 4))
    with pytest.raises(ValueError, match="dimension"):
        align_embedding_rows((A,), (row,), dimension=3)
    with pytest.raises(ValueError, match="unit normalized"):
        align_embedding_rows((A,), (row,), dimension=2, unit_normalized=True)
    assert align_embedding_rows((A,), (row,), dimension=2).rows[0].values == (3, 4)


@pytest.mark.parametrize("dimension", [0, -1, True, 2.0])
def test_invalid_dimension(dimension):
    with pytest.raises(ValueError):
        AlignedEmbeddings((RA,), dimension)


def test_aligned_batch_rejects_duplicate_objects_even_when_constructed_directly():
    with pytest.raises(ValueError, match="Duplicate"):
        AlignedEmbeddings((RA, RA), 2)


@pytest.mark.parametrize("obj,epoch", [("", "x"), ("x", ""), (" x", "x"), ("x", 1)])
def test_invalid_keys(obj, epoch):
    with pytest.raises(ValueError):
        ObservationKey(obj, epoch)
