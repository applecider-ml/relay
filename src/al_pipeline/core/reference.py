"""Private, immutable object-level reference values for acquisition providers.

These are data contracts, not authorization or oracle attestations. No training
rows, observation payloads, campaign mutations or numerical model products live here.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from typing import Iterable, Protocol


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def _identifier(value: object) -> bool:
    return isinstance(value, str) and bool(value) and value == value.strip()


@dataclass(frozen=True, slots=True)
class ReferenceLabel:
    """One label in the declared ordered taxonomy; not an oracle decision."""

    object_id: str = field(repr=False)
    class_index: int

    def __post_init__(self) -> None:
        if not _identifier(self.object_id):
            raise ValueError("Invalid reference object identifier.")
        if type(self.class_index) is not int or self.class_index < 0:
            raise ValueError("Invalid reference class index.")


@dataclass(frozen=True, slots=True)
class ReferencePopulation:
    dataset_id: str
    version: str
    taxonomy_id: str
    class_names: tuple[str, ...]
    labels: tuple[ReferenceLabel, ...] = field(repr=False)
    _class_counts: tuple[int, ...] = field(init=False, repr=False)
    _object_ids: frozenset[str] = field(init=False, repr=False)
    _row_set_id: str = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not all(_identifier(v) for v in (self.dataset_id, self.version, self.taxonomy_id)):
            raise ValueError("Invalid reference identity.")
        if isinstance(self.class_names, (str, bytes)):
            raise ValueError("Expected an ordered class sequence.")
        names = tuple(self.class_names)
        if (len(names) < 2 or not all(_identifier(n) for n in names)
                or len(set(names)) != len(names)):
            raise ValueError("Invalid reference taxonomy.")
        rows = tuple(self.labels)
        if not all(isinstance(row, ReferenceLabel) for row in rows):
            raise TypeError("Expected ReferenceLabel records.")
        ids = frozenset(row.object_id for row in rows)
        if len(ids) != len(rows):
            raise ValueError("Duplicate reference object.")
        counts = [0] * len(names)
        for row in rows:
            if row.class_index >= len(names):
                raise ValueError("Reference label outside taxonomy.")
            counts[row.class_index] += 1
        rows = tuple(sorted(rows, key=lambda row: row.object_id))
        object.__setattr__(self, "class_names", names)
        object.__setattr__(self, "labels", rows)
        object.__setattr__(self, "_class_counts", tuple(counts))
        object.__setattr__(self, "_object_ids", ids)
        object.__setattr__(self, "_row_set_id", _digest([r.object_id for r in rows]))

    @property
    def class_counts(self) -> tuple[int, ...]:
        return self._class_counts

    @property
    def object_ids(self) -> frozenset[str]:
        return self._object_ids

    @property
    def row_set_id(self) -> str:
        return self._row_set_id


@dataclass(frozen=True, slots=True)
class HistoricalReference:
    """Initial population and protected holdout membership, not training inputs."""

    initial: ReferencePopulation
    validation_ids: frozenset[str] = field(repr=False)
    test_ids: frozenset[str] = field(repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.initial, ReferencePopulation) or not self.initial.labels:
            raise ValueError("A nonempty initial reference is required.")
        if isinstance(self.validation_ids, (str, bytes)) or isinstance(self.test_ids, (str, bytes)):
            raise ValueError("Expected held-out identifier collections.")
        val, test = frozenset(self.validation_ids), frozenset(self.test_ids)
        if not val or not test or not all(_identifier(v) for v in val | test):
            raise ValueError("Nonempty, valid held-out memberships are required.")
        if val & test or self.initial.object_ids & (val | test):
            raise ValueError("Historical split overlap.")
        object.__setattr__(self, "validation_ids", val)
        object.__setattr__(self, "test_ids", test)

    def current_from_supplied_labels(
        self, additions: Iterable[ReferenceLabel],
    ) -> ReferencePopulation:
        """Pure snapshot construction, not an oracle or campaign implementation.

        Caller supplies the complete accepted additions in its own trusted context.
        An explicit empty iterable means initial-only; unknown history is not empty.
        Supplied records are structurally validated, not independently confirmed.
        """
        rows = tuple(additions)
        if not all(isinstance(r, ReferenceLabel) for r in rows):
            raise TypeError("Expected ReferenceLabel additions.")
        if not rows:
            return self.initial
        ids = {r.object_id for r in rows}
        if ids & (self.initial.object_ids | self.validation_ids | self.test_ids):
            raise ValueError("Addition overlaps historical membership.")
        version = _digest({"initial_version": self.initial.version,
                           "additions": sorted((r.object_id, r.class_index) for r in rows)})
        return ReferencePopulation(self.initial.dataset_id, version, self.initial.taxonomy_id,
                                   self.initial.class_names, self.initial.labels + rows)


class ReferenceProvider(Protocol):
    """Internal provider boundary; access control belongs to the execution service."""

    def load_initial(self) -> HistoricalReference: ...
