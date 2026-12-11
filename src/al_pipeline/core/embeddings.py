"""Private, model-independent observation-aligned embedding values.

Structural checks do not establish model lineage, freshness, or authorization.
The caller supplies the observation identities; no fallback to another epoch.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from numbers import Real
from typing import Iterable

import numpy as np


def _identifier(value: object) -> bool:
    return isinstance(value, str) and bool(value) and value == value.strip()


@dataclass(frozen=True, slots=True)
class ObservationKey:
    """One object and an adapter-defined, exact observation identity."""

    object_id: str = field(repr=False)
    observation_id: str = field(repr=False)

    def __post_init__(self) -> None:
        if not _identifier(self.object_id) or not _identifier(self.observation_id):
            raise ValueError("Invalid observation identity.")


@dataclass(frozen=True, slots=True)
class EmbeddingRow:
    key: ObservationKey = field(repr=False)
    values: tuple[float, ...] = field(repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.key, ObservationKey):
            raise TypeError("Expected an observation key.")
        values = tuple(self.values)
        if not values or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, Real)
                             for v in values):
            raise ValueError("Embedding must contain real numerical values.")
        try:
            values = tuple(float(v) for v in values)
        except (OverflowError, ValueError):
            raise ValueError("Invalid embedding values.") from None
        if not all(math.isfinite(v) for v in values) or not any(values):
            raise ValueError("Embedding must be finite and nonzero.")
        object.__setattr__(self, "values", values)


@dataclass(frozen=True, slots=True)
class AlignedEmbeddings:
    """Immutable rows in requested order, with exactly one row per object."""

    rows: tuple[EmbeddingRow, ...] = field(repr=False)
    dimension: int
    unit_normalized: bool = False

    def __post_init__(self) -> None:
        rows = tuple(self.rows)
        if type(self.dimension) is not int or self.dimension <= 0:
            raise ValueError("Invalid embedding dimension.")
        if type(self.unit_normalized) is not bool:
            raise TypeError("Expected a boolean normalization requirement.")
        if not rows or not all(isinstance(r, EmbeddingRow) for r in rows):
            raise ValueError("Expected nonempty embedding rows.")
        if len({r.key.object_id for r in rows}) != len(rows):
            raise ValueError("Duplicate embedding object.")
        for row in rows:
            if len(row.values) != self.dimension:
                raise ValueError("Embedding dimension mismatch.")
            if self.unit_normalized and not math.isclose(
                math.hypot(*row.values), 1.0, rel_tol=1e-4, abs_tol=1e-6,
            ):
                raise ValueError("Embedding is not unit normalized.")
        object.__setattr__(self, "rows", rows)

    @property
    def keys(self) -> tuple[ObservationKey, ...]:
        return tuple(r.key for r in self.rows)

    def as_matrix(self) -> np.ndarray:
        """Return a fresh matrix; mutations cannot change the frozen product."""
        return np.asarray([r.values for r in self.rows], dtype=float)


def align_embedding_rows(
    expected: Iterable[ObservationKey], rows: Iterable[EmbeddingRow], *,
    dimension: int, unit_normalized: bool = False,
) -> AlignedEmbeddings:
    """Reorder an unordered provider response; require exact complete coverage.

    An object with an incorrect observation is not a missing value to impute.
    No extra rows, silent drops, or automatic normalization are permitted.
    """
    keys = tuple(expected)
    if not keys or not all(isinstance(k, ObservationKey) for k in keys):
        raise ValueError("Expected nonempty requested observations.")
    wanted = {k.object_id: k for k in keys}
    if len(wanted) != len(keys):
        raise ValueError("Duplicate requested object.")
    actual = {}
    for row in rows:
        if not isinstance(row, EmbeddingRow):
            raise TypeError("Expected embedding rows.")
        oid = row.key.object_id
        if oid in actual:
            raise ValueError("Duplicate embedding object.")
        if oid not in wanted:
            raise ValueError("Unexpected embedding object.")
        if row.key != wanted[oid]:
            raise ValueError("Embedding observation mismatch.")
        actual[oid] = row
    if len(actual) != len(wanted):
        raise ValueError("Incomplete embedding coverage.")
    return AlignedEmbeddings(tuple(actual[k.object_id] for k in keys), dimension, unit_normalized)
