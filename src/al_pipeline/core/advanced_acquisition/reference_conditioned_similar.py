"""Explicit reference-conditioned SIMILAR inputs for the existing selector.

The original SimilarInput and candidate-only prototype remain unchanged.
Use the accepted class-conditioned products, predicted argmax residuals on
both sides, and the original float32 clipped-cosine kernel and lazy greedy.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .class_conditional_gradients import ClassConditionalGradientFactors, ReferenceConditionedGradients
from .similar import _kernel

POLICIES = ('similar_flcg', 'similar_flqmi_rare')


def rare_targets_from_initial_counts(class_names, counts):
    """Two rarest nonempty initial classes; ties by declared taxonomy order."""
    names, counts = tuple(class_names), tuple(counts)
    if (len(names) != len(counts) or len(names) < 2
            or any(not isinstance(n, str) or not n or n != n.strip() for n in names)
            or len(set(names)) != len(names)
            or any(type(c) is not int or c < 0 for c in counts)):
        raise ValueError('Invalid initial taxonomy/counts')
    ranked = sorted((i for i, count in enumerate(counts) if count > 0),
                    key=lambda i: (counts[i], i))
    if len(ranked) < 2:
        raise ValueError('Rare query needs two nonempty initial classes')
    return tuple(names[i] for i in ranked[:2])


def normalized_pseudo_factors(factors: ClassConditionalGradientFactors):
    """Original float32 per-factor normalization, with bias exactly once.

    Residuals are supplied by the actual head recipe; do not reconstruct
    softmax residuals or normalize geometric fusion embeddings in their place.
    An exactly zero residual is kept as zero (including self similarity).
    """
    if not isinstance(factors, ClassConditionalGradientFactors) or not factors.include_bias:
        raise ValueError('SIMILAR requires explicit class factors with bias')
    with np.errstate(over='ignore', invalid='ignore'):
        r = np.array(factors.pseudo_residuals(), dtype=np.float32, copy=True)
        h = np.column_stack((np.asarray(factors.features, dtype=np.float32),
                             np.ones(len(r), dtype=np.float32)))
        for a in (r, h):
            norm = np.linalg.norm(a, axis=1, keepdims=True)
            if not np.isfinite(a).all() or not np.isfinite(norm).all():
                raise ValueError('SIMILAR float32 gradient normalization overflow')
            a /= np.maximum(norm, np.float32(1e-10))
    return r, h


@dataclass(frozen=True, slots=True, eq=False)
class ReferenceConditionedSimilarInput:
    """Duck-compatible input to the unchanged SimilarScorer/SimilarSelector.

    Full aligned products are mandatory. Confirmed labels may only filter the
    rare query set, never choose the gradient label. The caller must attest
    model, taxonomy, population and exact observation provenance upstream.
    """
    factors: ReferenceConditionedGradients = field(repr=False)
    policy: str
    reference_labels: tuple[str, ...] = field(default=(), repr=False)
    rare_classes: tuple[str, ...] = ()

    def __post_init__(self):
        if not isinstance(self.factors, ReferenceConditionedGradients) or not self.factors.candidate.include_bias:
            raise ValueError('Expected aligned reference-conditioned gradient factors with bias')
        if self.policy not in POLICIES:
            raise ValueError('Expected a conditioned SIMILAR policy')
        if isinstance(self.reference_labels, (str, bytes)) or isinstance(self.rare_classes, (str, bytes)):
            raise ValueError('Expected label/class sequences')
        labels, rare = tuple(self.reference_labels), tuple(self.rare_classes)
        if self.policy == 'similar_flcg':
            if labels or rare:
                raise ValueError('FLCG does not consume confirmed class labels or rare targets')
        elif (len(labels) != len(self.reference_ids)
                or len(rare) != 2
                or any(not isinstance(v, str) or not v or v != v.strip() for v in (*labels, *rare))
                or len(set(rare)) != 2
                or not any(v in rare for v in labels)):
            raise ValueError('Rare query requires aligned confirmed labels, two targets and a nonempty query')
        object.__setattr__(self, 'reference_labels', labels)
        object.__setattr__(self, 'rare_classes', rare)

    @property
    def candidate_ids(self):
        return self.factors.candidate.object_ids

    @property
    def reference_ids(self):
        return self.factors.reference.object_ids

    @property
    def query_indices(self):
        return tuple(i for i, label in enumerate(self.reference_labels) if label in self.rare_classes)

    def build(self):
        u = normalized_pseudo_factors(self.factors.candidate)
        l = normalized_pseudo_factors(self.factors.reference)
        if self.policy == 'similar_flcg':
            # Original FL conditional gain baseline over all usable L anchors.
            return _kernel(u, u), _kernel(u, l).max(axis=1)
        ix = np.asarray(self.query_indices, dtype=np.int64)
        # Original FL2MI, not FL1MI: Q-by-U kernel, no weighting or resampling.
        return _kernel((l[0][ix], l[1][ix]), u), None
