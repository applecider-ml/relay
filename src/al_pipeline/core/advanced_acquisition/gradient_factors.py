"""Explicit pseudo-label gradient inputs; independent of any model runtime."""

from dataclasses import dataclass
import numpy as np


def _matrix(value, name):
    a = np.asarray(value)
    if a.ndim != 2 or min(a.shape) < 1 or a.dtype.kind not in "fiu" or not np.isfinite(a).all():
        raise ValueError(f"Invalid {name} matrix")
    a = np.array(a, dtype=np.float64, copy=True)
    a.flags.writeable = False
    return a


@dataclass(frozen=True, slots=True)
class PseudoLabelGradientFactors:
    """Rows contain actual affine inputs and NLL pseudo-label residuals.

    Bias is appended exactly once. Recipe identifies the gradient definition,
    not model/checkpoint provenance (which must be checked upstream).
    """

    candidate_ids: tuple[str, ...]
    probabilities: np.ndarray
    features: np.ndarray
    residuals: np.ndarray
    recipe: str
    include_bias: bool = True

    def __post_init__(self):
        ids = tuple(self.candidate_ids)
        p, h, r = (
            _matrix(getattr(self, name), name)
            for name in ("probabilities", "features", "residuals")
        )
        if (
            len(ids) != len(p)
            or len(set(ids)) != len(ids)
            or any(not isinstance(i, str) or not i for i in ids)
        ):
            raise ValueError("Invalid or misaligned gradient IDs")
        if p.shape != r.shape or p.shape[1] < 2 or len(h) != len(p):
            raise ValueError("Misaligned gradient factors")
        if np.any((p < 0) | (p > 1)) or not np.allclose(p.sum(1), 1, atol=1e-6, rtol=1e-6):
            raise ValueError("Invalid predictive probabilities")
        if (
            not isinstance(self.recipe, str)
            or not self.recipe.strip()
            or type(self.include_bias) is not bool
        ):
            raise ValueError("Missing recipe or invalid bias flag")
        for name, value in [
            ("candidate_ids", ids),
            ("probabilities", p),
            ("features", h),
            ("residuals", r),
        ]:
            object.__setattr__(self, name, value)

    def require_alignment(self, ids, probabilities, features, *, include_bias):
        if (
            tuple(ids) != self.candidate_ids
            or include_bias != self.include_bias
            or not np.array_equal(probabilities, self.probabilities)
            or not np.array_equal(features, self.features)
        ):
            raise ValueError("Explicit gradient factors do not match ordered policy inputs")

    def factors(self):
        h = self.features
        if self.include_bias:
            h = np.column_stack((h, np.ones(len(h))))
        return self.residuals, h

    def normalized_factors(self):
        # Preserve RELAY SIMILAR's float32 normalization convention.
        r, h = (np.array(a, dtype=np.float32, copy=True) for a in self.factors())
        for a in (r, h):
            norm = np.linalg.norm(a, axis=1, keepdims=True)
            if not np.isfinite(norm).all():
                raise ValueError("Gradient norm overflow")
            a /= np.maximum(norm, 1e-10)
        return r, h
