"""Independent dense projected-Fisher checks and backward compatibility."""
from dataclasses import replace

import numpy as np
import pytest

from al_pipeline.core.advanced_acquisition.class_conditional_gradients import (
    ClassConditionalGradientFactors, ReferenceConditionedGradients,
)
from al_pipeline.core.advanced_acquisition.fisher_batch import FisherBatchInput


def make(seed=135, *, softmax=False, zero=False):
    rng = np.random.default_rng(seed)
    def factors(prefix, n):
        p = rng.dirichlet(np.ones(4), size=n)
        h = rng.normal(size=(n, 5))
        slope = np.ones_like(p) if softmax else rng.uniform(0., .3, size=p.shape)
        if zero:
            slope[:] = 0.
        residuals = (p[:, None, :] - np.eye(4)[None, :, :]) * slope[:, None, :]
        return ClassConditionalGradientFactors(tuple(f'{prefix}{i}' for i in range(n)),
                                               p, h, residuals, 'fixture')
    return ReferenceConditionedGradients(factors('u', 8), factors('l', 5))


def dense_reference(pair, *, rank=32, ridge=1., seed=271828, k=5):
    """Independent explicit Kronecker products and full matrix inverses."""
    a, b = pair.candidate, pair.reference
    h = np.concatenate((a.features, b.features))
    scale = np.sqrt(np.mean(h ** 2)) or 1.
    c = a.probabilities.shape[1]
    proj = np.random.default_rng(seed).normal(size=(c * (h.shape[1] + 1), rank)) / np.sqrt(rank)
    fs = []
    zs = []
    for f in (a, b):
        for p, h, r in zip(f.probabilities, f.features, f.residuals, strict=True):
            z = np.stack([-np.kron(ry, np.r_[h / scale, 1.]) @ proj * np.sqrt(py)
                          for ry, py in zip(r, p, strict=True)])
            fs.append(z.T @ z)
            zs.append(z)
    n = len(a.object_ids)
    target = np.mean(fs[:n], axis=0)
    information = ridge * np.eye(rank) + np.sum(fs[n:], axis=0)
    initial = None
    remaining = list(range(n))
    chosen, gains = [], []
    for _ in range(k):
        risk = np.trace(target @ np.linalg.inv(information))
        scores = [risk - np.trace(target @ np.linalg.inv(information + fs[i])) for i in remaining]
        if initial is None:
            initial = np.asarray(scores)
        j = int(np.argmax(scores))
        index = remaining.pop(j)
        chosen.append(index)
        gains.append(scores[j])
        information += fs[index]
    return np.asarray(zs), target, initial, chosen, gains


@pytest.mark.parametrize('seed', [135, 246, 357])
@pytest.mark.parametrize('rank', [4, 32])
def test_dense_projection_and_dynamic_objective(seed, rank):
    pair = make(seed)
    data = FisherBatchInput.from_gradient_factors(pair, rank=rank)
    zs, target, initial, chosen, gains = dense_reference(pair, rank=rank)
    eng = data.engine
    np.testing.assert_allclose(np.concatenate((eng.z, eng.labeled)), zs, atol=1e-14, rtol=1e-12)
    np.testing.assert_allclose(eng.target, target, atol=1e-14, rtol=1e-12)
    np.testing.assert_allclose(eng.initial_gains(), initial, atol=1e-13, rtol=1e-9)
    actual, scores = eng.select(5)
    assert actual.tolist() == chosen
    np.testing.assert_allclose(scores, gains, atol=1e-13, rtol=1e-9)


@pytest.mark.parametrize('seed', [135, 246, 357])
def test_softmax_explicit_path_reproduces_legacy(seed):
    pair = make(seed, softmax=True)
    a, b = pair.candidate, pair.reference
    original = FisherBatchInput(a.object_ids, a.probabilities, a.features, b.probabilities, b.features)
    explicit = FisherBatchInput.from_gradient_factors(pair)
    np.testing.assert_allclose(explicit.engine.z, original.engine.z, atol=1e-14, rtol=1e-12)
    np.testing.assert_allclose(explicit.engine.labeled, original.engine.labeled, atol=1e-14, rtol=1e-12)
    for k in (0, 1, 5, 8):
        i, s = original.engine.select(k)
        j, t = explicit.engine.select(k)
        np.testing.assert_array_equal(i, j)
        np.testing.assert_allclose(s, t, atol=1e-13, rtol=1e-10)


def test_evidential_factors_change_fisher_and_zero_stays_zero():
    pair = make()
    a, b = pair.candidate, pair.reference
    explicit = FisherBatchInput.from_gradient_factors(pair)
    legacy = FisherBatchInput(a.object_ids, a.probabilities, a.features, b.probabilities, b.features)
    assert not np.allclose(explicit.engine.initial_gains(), legacy.engine.initial_gains())
    zero = FisherBatchInput.from_gradient_factors(make(zero=True))
    np.testing.assert_array_equal(zero.engine.initial_gains(), np.zeros(8))
    ix, scores = zero.engine.select(8)
    np.testing.assert_array_equal(ix, np.arange(8))
    np.testing.assert_array_equal(scores, np.zeros(8))


@pytest.mark.parametrize('bad', ['recipe', 'bias', 'overlap', 'width', 'classes'])
def test_reject_incompatible_pairs(bad):
    pair = make()
    a, b = pair.candidate, pair.reference
    if bad == 'recipe':
        b = replace(b, recipe='other')
    elif bad == 'bias':
        b = replace(b, include_bias=False)
    elif bad == 'overlap':
        b = replace(b, object_ids=(a.object_ids[0], *b.object_ids[1:]))
    elif bad == 'width':
        b = replace(b, features=b.features[:, :2])
    else:
        b = replace(b, probabilities=np.full((5, 2), .5), residuals=np.zeros((5, 2, 2)))
    with pytest.raises(ValueError):
        ReferenceConditionedGradients(a, b)


@pytest.mark.parametrize('bad', ['empty', 'duplicate', 'shape', 'nan', 'negative', 'bool', 'missing_recipe'])
def test_reject_invalid_factors(bad):
    a = make().candidate
    changes = {
        'empty': {'object_ids': ()},
        'duplicate': {'object_ids': (a.object_ids[0],) * len(a.object_ids)},
        'shape': {'residuals': a.residuals[:, 0]},
        'nan': {'features': np.full(a.features.shape, np.nan)},
        'negative': {'probabilities': -a.probabilities},
        'bool': {'features': np.ones(a.features.shape, dtype=bool)},
        'missing_recipe': {'recipe': ''},
    }
    with pytest.raises(ValueError):
        replace(a, **changes[bad])


@pytest.mark.parametrize('bad', ['candidate_ids', 'labeled_ids', 'probabilities', 'embeddings',
                                  'labeled_probabilities', 'labeled_embeddings', 'missing_ids'])
def test_fisher_explicit_alignment(bad):
    pair = make()
    a, b = pair.candidate, pair.reference
    kw = dict(candidate_ids=a.object_ids, probabilities=a.probabilities, embeddings=a.features,
              labeled_probabilities=b.probabilities, labeled_embeddings=b.features,
              labeled_ids=b.object_ids, gradient_factors=pair)
    if bad == 'missing_ids':
        kw['labeled_ids'] = None
    else:
        kw[bad] = kw[bad][::-1]
    with pytest.raises(ValueError):
        FisherBatchInput(**kw)


def test_bias_once_and_immutable_factors():
    pair = make()
    a = pair.candidate
    h = a.features.copy()
    other = replace(a, features=h)
    h[:] = 0
    np.testing.assert_array_equal(other.features, a.features)
    for arr in (other.features, other.probabilities, other.residuals):
        with pytest.raises(ValueError):
            arr.setflags(write=True)
    expected = a.residuals[np.arange(len(a.object_ids)), a.probabilities.argmax(1)]
    np.testing.assert_array_equal(a.pseudo_residuals(), expected)
    with pytest.raises(ValueError, match='bias'):
        FisherBatchInput.from_gradient_factors(ReferenceConditionedGradients(
            replace(a, include_bias=False), replace(pair.reference, include_bias=False)))


def test_query_with_original_pool_and_selector():
    from al_pipeline.core.advanced_acquisition.fisher_batch import FisherBatchScorer, FisherBatchSelector
    from al_pipeline.core.loop import ActiveLearningLoop
    from al_pipeline.core.pool import Pool
    pair = make()
    inp = FisherBatchInput.from_gradient_factors(pair)
    ids = list(pair.candidate.object_ids)
    pool = Pool(unlabeled_ids=ids)
    scorer, selector = FisherBatchScorer(), FisherBatchSelector(inp)
    out = ActiveLearningLoop(scorer=scorer, selector=selector, pool=pool).query(
        ids=ids, acquisition_data=inp, k=5)
    ix, scores = inp.engine.select(5)
    assert out.indices.tolist() == ix.tolist()
    np.testing.assert_allclose(out.scores, scores)
    assert out.metadata['gradient_definition'] == 'fixture'
    assert pool.unlabeled_ids == frozenset(ids) and not pool.pending_ids
    pool.mark_pending([ids[0]])
    with pytest.raises(ValueError, match='precisely current'):
        selector.select(ids=ids, scores=scorer.score(inp), k=5, pool=pool)
