"""Explicit class-conditioned affine gradient factors, independent of model runtime."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def _array(value, ndim, name):
    arr = np.asarray(value)
    if arr.ndim != ndim or min(arr.shape) < 1 or arr.dtype.kind not in 'fiu':
        raise ValueError(f'Invalid {name} array')
    arr = np.ascontiguousarray(arr, dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError(f'Nonfinite {name} array')
    # Immutable backing, including against setflags(write=True).
    return np.frombuffer(arr.tobytes(), dtype=np.float64).reshape(arr.shape)


@dataclass(frozen=True, slots=True, eq=False)
class ClassConditionalGradientFactors:
    """One row per object; residual axes are (object, hypothetical label, logit).

    Residuals are derivatives of predictive categorical NLL with respect to
    actual final affine logits. Features are the unaugmented affine input.
    No true labels, normalization or feature/gradient recipe inference occurs
    here. The provider separately establishes model and observation identity.
    """

    object_ids: tuple[str, ...] = field(repr=False)
    probabilities: np.ndarray = field(repr=False)
    features: np.ndarray = field(repr=False)
    residuals: np.ndarray = field(repr=False)
    recipe: str
    include_bias: bool = True

    def __post_init__(self):
        if isinstance(self.object_ids, (str, bytes)):
            raise ValueError('Expected object ID sequence')
        ids = tuple(self.object_ids)
        if (not ids or any(not isinstance(i, str) or not i or i != i.strip() for i in ids)
                or len(set(ids)) != len(ids)):
            raise ValueError('Invalid or duplicate gradient object IDs')
        p = _array(self.probabilities, 2, 'probability')
        h = _array(self.features, 2, 'feature')
        r = _array(self.residuals, 3, 'residual')
        n, c = p.shape
        if len(ids) != n or len(h) != n or c < 2 or r.shape != (n, c, c):
            raise ValueError('Misaligned class-conditioned gradient factors')
        if np.any((p < 0) | (p > 1)) or not np.allclose(p.sum(1), 1., atol=1e-6, rtol=1e-6):
            raise ValueError('Invalid predictive probabilities')
        if (not isinstance(self.recipe, str) or not self.recipe or self.recipe != self.recipe.strip()
                or type(self.include_bias) is not bool):
            raise ValueError('Invalid gradient recipe or bias flag')
        for name, value in (('object_ids', ids), ('probabilities', p), ('features', h), ('residuals', r)):
            object.__setattr__(self, name, value)

    def require_alignment(self, ids, probabilities, features):
        if (tuple(ids) != self.object_ids or not np.array_equal(probabilities, self.probabilities)
                or not np.array_equal(features, self.features)):
            raise ValueError('Class-conditioned factors do not match ordered policy inputs')

    def pseudo_residuals(self):
        """Argmax predicted class, including for reference rows; never true labels."""
        return self.residuals[np.arange(len(self.object_ids)), self.probabilities.argmax(1)]


@dataclass(frozen=True, slots=True, eq=False)
class ReferenceConditionedGradients:
    """Compatible factor layouts in disjoint candidate and labeled row sets.

    Exact model, taxonomy, product and observation provenance is the caller's
    responsibility. Reference labels are not part of this numerical contract.
    """

    candidate: ClassConditionalGradientFactors
    reference: ClassConditionalGradientFactors

    def __post_init__(self):
        a, b = self.candidate, self.reference
        if not isinstance(a, ClassConditionalGradientFactors) or not isinstance(b, ClassConditionalGradientFactors):
            raise TypeError('Expected explicit candidate and reference gradient factors')
        if (a.recipe != b.recipe or a.include_bias != b.include_bias
                or a.features.shape[1] != b.features.shape[1]
                or a.probabilities.shape[1] != b.probabilities.shape[1]):
            raise ValueError('Incompatible candidate/reference gradient factors')
        if set(a.object_ids) & set(b.object_ids):
            raise ValueError('Candidate/reference gradient membership overlaps')
