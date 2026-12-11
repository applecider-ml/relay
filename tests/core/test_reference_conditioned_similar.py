"""Independent dense-gradient/set-objective comparisons for conditioned SIMILAR."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from al_pipeline.core.advanced_acquisition.class_conditional_gradients import (
    ClassConditionalGradientFactors, ReferenceConditionedGradients,
)
from al_pipeline.core.advanced_acquisition.reference_conditioned_similar import (
    ReferenceConditionedSimilarInput, normalized_pseudo_factors, rare_targets_from_initial_counts,
)
from al_pipeline.core.advanced_acquisition.similar import SimilarInput, SimilarScorer, SimilarSelector


def fixture(*, softmax=False, seed=135, zeros=False):
    rng = np.random.default_rng(seed)
    factors = []
    for prefix, n in [('u', 12), ('l', 8)]:
        p = rng.dirichlet(np.ones(4), size=n)
        h = rng.normal(size=(n, 5))
        slope = np.ones((n, 4)) if softmax else rng.uniform(.01, .5, (n, 4))
        r = (p[:, None, :] - np.eye(4)[None]) * slope[:, None, :]
        if zeros:
            r[0] = 0
        factors.append(ClassConditionalGradientFactors(tuple(f'{prefix}{i}' for i in range(n)),
                                                        p, h, r, 'fixture'))
    return ReferenceConditionedGradients(*factors)


LABELS = ('A', 'B', 'C', 'D', 'B', 'D', 'C', 'A')
RARE = ('B', 'D')


def make_data(policy, factors=None):
    if factors is None:
        factors = fixture()
    return ReferenceConditionedSimilarInput(factors, policy,
        LABELS if policy == 'similar_flqmi_rare' else (),
        RARE if policy == 'similar_flqmi_rare' else ())


def dense(f):
    # Independent class-major flattened Kronecker gradients and original
    # separate factor-norm floors, without calling the production normalizer.
    output = []
    for p, h, r in zip(f.probabilities, f.features, f.residuals, strict=True):
        v = r[int(np.argmax(p))]
        h = np.r_[h, 1.]
        output.append(np.kron(v, h) / (max(np.linalg.norm(v), 1e-10) * max(np.linalg.norm(h), 1e-10)))
    return np.asarray(output)


def objective(data, indices):
    u = dense(data.factors.candidate)
    l = dense(data.factors.reference)
    if data.policy == 'similar_flcg':
        base = np.clip(u @ l.T, 0, 1).max(1)
        if not indices:
            return 0.
        gain = np.clip(u @ u[indices].T, 0, 1).max(1)
        return float((np.maximum(gain, base) - base).sum())
    q = l[[i for i, label in enumerate(data.reference_labels) if label in data.rare_classes]]
    if not indices:
        return 0.
    k = np.clip(q @ u[indices].T, 0, 1)
    return float(k.max(1).sum() + k.max(0).sum())


def select(data, k):
    # Selector's pool contract only needs the exact eligible set.
    return SimilarSelector(data).select(ids=data.candidate_ids, scores=SimilarScorer().score(data),
        k=k, pool=SimpleNamespace(unlabeled_ids=frozenset(data.candidate_ids)))


@pytest.mark.parametrize('policy', ['similar_flcg', 'similar_flqmi_rare'])
@pytest.mark.parametrize('seed', [135, 246, 357])
def test_independent_dense_and_greedy(policy, seed):
    data = make_data(policy, fixture(seed=seed))
    a, b = data.build()
    u, l = dense(data.factors.candidate), dense(data.factors.reference)
    if policy == 'similar_flcg':
        np.testing.assert_allclose(a, np.clip(u @ u.T, 0, 1), atol=3e-7)
        np.testing.assert_allclose(b, np.clip(u @ l.T, 0, 1).max(1), atol=3e-7)
    else:
        np.testing.assert_allclose(a, np.clip(l[list(data.query_indices)] @ u.T, 0, 1), atol=3e-7)
        assert b is None
    result = select(data, 7)
    chosen = []
    for index, value in zip(result.indices, result.scores, strict=True):
        gains = {i: objective(data, [*chosen, i]) - objective(data, chosen)
                 for i in range(len(u)) if i not in chosen}
        assert gains[int(index)] == pytest.approx(max(gains.values()), abs=3e-6)
        assert value == pytest.approx(gains[int(index)], abs=3e-6)
        chosen.append(int(index))
    assert result.scores.sum() == pytest.approx(objective(data, chosen), abs=3e-6)


@pytest.mark.parametrize('policy', ['similar_flcg', 'similar_flqmi_rare'])
def test_legacy_softmax_parity(policy):
    f = fixture(softmax=True)
    data = make_data(policy, f)
    a, b = f.candidate, f.reference
    old = SimilarInput(a.object_ids, a.probabilities, a.features,
                       b.object_ids, b.probabilities, b.features,
                       data.reference_labels, data.rare_classes, policy)
    old_k, old_base = old.build()
    new_k, new_base = data.build()
    np.testing.assert_allclose(new_k, old_k, atol=3e-7)
    if old_base is not None:
        np.testing.assert_allclose(new_base, old_base, atol=3e-7)
    assert select(data, 8).ids == select(old, 8).ids
    np.testing.assert_allclose(select(data, 8).scores, select(old, 8).scores, atol=2e-6)


@pytest.mark.parametrize('policy', ['similar_flcg', 'similar_flqmi_rare'])
def test_zero_gradients_and_full_budget(policy):
    f = fixture(zeros=True)
    data = make_data(policy, f)
    matrix, _ = data.build()
    assert np.all(matrix[:, 0] == 0)
    assert len(select(data, 12).ids) == 12
    assert len(set(select(data, 12).ids)) == 12
    assert len(select(data, 0).ids) == 0
    assert np.isfinite(select(data, 12).scores).all()
    all_zero = replace(f, candidate=replace(f.candidate, residuals=np.zeros_like(f.candidate.residuals)))
    zero = select(make_data(policy, all_zero), 12)
    assert tuple(zero.ids) == f.candidate.object_ids
    assert np.all(zero.scores == 0)


def test_confirmed_labels_only_filter_rare_set():
    f = fixture()
    a = make_data('similar_flqmi_rare', f)
    b = replace(a, reference_labels=tuple('D' if x == 'B' else 'B' if x == 'D' else x
                                         for x in LABELS))
    np.testing.assert_array_equal(a.build()[0], b.build()[0])
    assert select(a, 6).ids == select(b, 6).ids
    c = replace(a, reference_labels=LABELS[::-1])
    assert c.query_indices != a.query_indices
    assert not np.array_equal(a.build()[0], c.build()[0])


def test_actual_evidential_residual_not_softmax():
    a = make_data('similar_flcg', fixture())
    b = make_data('similar_flcg', fixture(softmax=True))
    # Same seed gives same probabilities/features only if slopes do not alter
    # RNG state for later rows; candidate inputs are identical in both cases.
    np.testing.assert_array_equal(a.factors.candidate.probabilities, b.factors.candidate.probabilities)
    np.testing.assert_array_equal(a.factors.candidate.features, b.factors.candidate.features)
    assert not np.allclose(a.build()[0], b.build()[0])


def test_normalization_floor_and_bias():
    a = fixture().candidate
    r = np.zeros_like(a.residuals)
    r[:, :, 0] = 1e-12
    f = replace(a, residuals=r, features=np.zeros_like(a.features))
    rv, hv = normalized_pseudo_factors(f)
    np.testing.assert_allclose(rv[:, 0], .01, rtol=1e-6)
    np.testing.assert_array_equal(hv[:, -1], 1.)
    np.testing.assert_array_equal(hv[:, :-1], 0.)
    with pytest.raises(ValueError, match='overflow'):
        normalized_pseudo_factors(replace(f, features=np.full_like(f.features, 1e30)))
    with pytest.raises(ValueError, match='bias'):
        normalized_pseudo_factors(replace(f, include_bias=False))


@pytest.mark.parametrize('changes', [dict(policy='similar_fl'), dict(reference_labels=LABELS),
                                     dict(rare_classes=RARE)])
def test_flcg_invalid_scope(changes):
    with pytest.raises(ValueError):
        replace(make_data('similar_flcg'), **changes)


@pytest.mark.parametrize('changes', [dict(reference_labels=LABELS[:-1]), dict(rare_classes=('X', 'Y')),
                                     dict(rare_classes=('B', 'B')), dict(rare_classes=('B',)),
                                     dict(reference_labels=('',) * 8)])
def test_rare_invalid_scope(changes):
    with pytest.raises(ValueError):
        replace(make_data('similar_flqmi_rare'), **changes)


def test_one_rare_class_without_usable_rows_is_not_substituted():
    data = replace(make_data('similar_flqmi_rare'), rare_classes=('B', 'X'))
    assert data.query_indices == (1, 4)
    assert data.build()[0].shape == (2, 12)


def test_rare_counts_ignore_empty_classes_and_tie_by_taxonomy():
    names = ('A', 'B', 'C', 'D', 'E')
    assert rare_targets_from_initial_counts(names, (0, 7, 2, 2, 3)) == ('C', 'D')
    assert rare_targets_from_initial_counts(names, (0, 7, 2, 3, 1)) == ('E', 'C')
    # A smaller usable subset would misleadingly change rare targets.
    assert rare_targets_from_initial_counts(names, (0, 1, 2, 2, 3)) == ('B', 'C')


@pytest.mark.parametrize('names, counts', [(('A', 'B'), (0, 1)), (('A', 'A'), (1, 1)),
                                          (('A', 'B'), (1, -1)), (('A', 'B'), (1, True)),
                                          (('A', 'B'), (1,)), (('A', 'B'), (1, 1.2))])
def test_invalid_initial_counts(names, counts):
    with pytest.raises(ValueError):
        rare_targets_from_initial_counts(names, counts)
