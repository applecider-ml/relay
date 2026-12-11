import numpy as np
import pytest
from al_pipeline.core.advanced_acquisition.gradient_factors import PseudoLabelGradientFactors
from al_pipeline.core.advanced_acquisition.badge import (
    BadgeInput,
    BadgeGradientNormScorer,
    BadgeSelector,
)
from al_pipeline.core.advanced_acquisition.similar import SimilarInput, SimilarSelector
from al_pipeline.core.scoring.bald import BALDInput, BALDScorer
from al_pipeline.core.types import ClassificationPredictions
from al_pipeline.core.pool import Pool

IDS = ("a", "b", "c", "d")
P = np.array([[0.7, 0.3], [0.6, 0.4], [0.4, 0.6], [0.5, 0.5]])
H = np.array([[1.0, 2.0], [-1.0, 2.0], [0.0, 3.0], [0.0, 0.0]])
R = P - np.eye(2)[P.argmax(1)]


def make(r=R):
    return PseudoLabelGradientFactors(IDS, P, H, r, "fixture")


def badge(g=None):
    return BadgeInput(ClassificationPredictions(P, "probabilities"), H, IDS, gradient_factors=g)


def similar(g=None):
    return SimilarInput(IDS, P, H, candidate_gradient_factors=g)


def select_badge(data):
    return BadgeSelector(data, seed=135).select(
        ids=IDS, scores=BadgeGradientNormScorer().score(data), k=3, pool=Pool.from_ids(IDS)
    )


def test_legacy_and_explicit_softmax_agree():
    np.testing.assert_array_equal(
        badge().dense_gradient_embeddings(), badge(make()).dense_gradient_embeddings()
    )
    assert select_badge(badge()).ids == select_badge(badge(make())).ids
    np.testing.assert_allclose(similar().build()[0], similar(make()).build()[0], atol=1e-6)


def test_evidential_factors_consumed():
    g = make(R * np.array([0.1, 0.8]))
    b = badge(g)
    d = b.dense_gradient_embeddings()
    expected = (g.residuals[:, :, None] * g.factors()[1][:, None, :]).reshape(4, -1)
    np.testing.assert_allclose(d, expected)
    np.testing.assert_allclose(BadgeGradientNormScorer().score(b), (expected**2).sum(1))
    assert not np.allclose(
        BadgeGradientNormScorer().score(b), BadgeGradientNormScorer().score(badge())
    )
    v = expected / np.maximum(np.linalg.norm(expected, axis=1, keepdims=True), 1e-10)
    kernel = np.clip(v @ v.T, 0, 1)
    np.testing.assert_allclose(similar(g).build()[0], kernel, atol=1e-6)
    sel = SimilarSelector(similar(g))
    out = sel.select(ids=IDS, scores=sel.initial_gains(), k=3, pool=Pool.from_ids(IDS))
    covered = np.zeros(4)
    for i, score in zip(out.indices, out.scores):
        np.testing.assert_allclose(score, np.maximum(kernel[:, i] - covered, 0).sum(), atol=1e-6)
        covered = np.maximum(covered, kernel[:, i])


def test_reject_alignment_and_reference_scope():
    g = make()
    with pytest.raises(ValueError):
        BadgeInput(ClassificationPredictions(P, "probabilities"), H, IDS[::-1], gradient_factors=g)
    with pytest.raises(ValueError):
        SimilarInput(IDS, P, H + 1, candidate_gradient_factors=g)
    with pytest.raises(ValueError):
        SimilarInput(IDS, P, H, policy="similar_flcg", candidate_gradient_factors=g)


def test_zero_gradients_and_bald():
    g = make(np.zeros_like(R))
    np.testing.assert_array_equal(similar(g).build()[0], 0)
    assert len(set(select_badge(badge(g)).ids)) == 3
    draws = np.repeat(P[:, None, :], 20, axis=1)
    np.testing.assert_allclose(BALDScorer().score(BALDInput(draws)), 0, atol=1e-12)
    draws[0, 0] = [0.1, 0.9]
    assert BALDScorer().score(BALDInput(draws))[0] > 0
