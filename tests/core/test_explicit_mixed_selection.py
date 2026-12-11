"""Independent mixed-arm objective checks with distinct affine/geometry inputs."""
from dataclasses import replace

import numpy as np
import pytest

from al_pipeline.core.advanced_acquisition.fisher_batch import FisherBatchInput
from al_pipeline.core.meta_acquisition.mixed_selection import select_mixed_batch
from al_pipeline.core.experiments.batch_policy import BatchAcquisitionConfig
from al_pipeline.core.types import ClassificationPredictions
from test_reference_conditioned_fisher import make, dense_reference

DIV = 'entropy_diversity'
BAL = 'entropy_balanced_explore'
FISH = 'fisher_batch'


def inputs(seed=135, *, zero=False, softmax=False):
    pair = make(seed, zero=zero, softmax=softmax)
    a = pair.candidate
    geom = np.random.default_rng(seed + 1).normal(size=(len(a.object_ids), 3))
    return pair, geom


def select(pair, geom, arms, **kwargs):
    a = pair.candidate
    params = dict(object_ids=a.object_ids,
                  predictions=ClassificationPredictions(a.probabilities, 'probabilities'),
                  embeddings=geom, confirmed_counts=(40, 4, 17, 3), arm_assignments=arms,
                  exploration_rng=np.random.default_rng(42), gradient_factors=pair)
    params.update(kwargs)
    return select_mixed_batch(**params)


@pytest.mark.parametrize('seed', [135, 246, 357])
def test_fisher_only_matches_standalone_with_distinct_geometry(seed):
    pair, geom = inputs(seed)
    a = select(pair, geom, (FISH,) * 8)
    ix, gains = FisherBatchInput.from_gradient_factors(pair).engine.select(8)
    np.testing.assert_array_equal(a.indices, ix)
    np.testing.assert_allclose(a.scores, gains, atol=1e-13, rtol=1e-9)
    b = select(pair, geom * 100., (FISH,) * 8)
    np.testing.assert_array_equal(a.indices, b.indices)
    np.testing.assert_array_equal(a.scores, b.scores)


@pytest.mark.parametrize('seed', [135, 246, 357])
@pytest.mark.parametrize('arms', [(DIV, FISH, BAL, FISH, DIV, FISH, BAL, FISH),
                                  (BAL, FISH, DIV, FISH), (FISH, DIV, FISH, BAL, FISH)])
def test_every_fisher_step_accounts_for_all_other_arms(seed, arms):
    pair, geom = inputs(seed)
    result = select(pair, geom, arms)
    z, target, *_ = dense_reference(pair)
    n = len(geom)
    fs = np.array([a.T @ a for a in z])
    info = np.eye(32) + fs[n:].sum(axis=0)
    used = set()
    assert result.metadata['arm_assignments'] == list(arms)
    for i, score, arm in zip(result.indices, result.scores, arms, strict=True):
        i = int(i)
        assert i not in used
        if arm == FISH:
            remaining = [j for j in range(n) if j not in used]
            risk = np.trace(target @ np.linalg.inv(info))
            gains = np.array([risk - np.trace(target @ np.linalg.inv(info + fs[j])) for j in remaining])
            assert i == remaining[int(gains.argmax())]
            assert score == pytest.approx(gains.max(), abs=1e-13, rel=1e-9)
        info += fs[i]
        used.add(i)
    assert len(used) == len(arms)


@pytest.mark.parametrize('seed', [135, 246, 357])
def test_diversity_accounts_for_other_arms(seed):
    pair, geom = inputs(seed)
    arms = (BAL, DIV, FISH, DIV, BAL, DIV, FISH, DIV)
    result = select(pair, geom, arms)
    # Four diversity pulls: full shortlist for eight candidates.
    normalized = geom / np.linalg.norm(geom, axis=1, keepdims=True)
    p = pair.candidate.probabilities
    entropy = -(p * np.log(p)).sum(1)
    shortlist = sorted(range(len(geom)), key=lambda i: (-entropy[i], i))
    used = []
    for i, score, arm in zip(result.indices, result.scores, arms, strict=True):
        i = int(i)
        if arm == DIV:
            remaining = [j for j in shortlist if j not in used]
            d = [min(np.sum((normalized[j] - normalized[k]) ** 2) for k in used) for j in remaining]
            assert i == remaining[int(np.argmax(d))]
            assert score == pytest.approx(max(d), abs=1e-12)
        used.append(i)


@pytest.mark.parametrize('arm', [DIV, BAL, FISH])
def test_explicit_softmax_same_as_legacy_when_features_match(arm):
    pair, _ = inputs(softmax=True)
    a, b = pair.candidate, pair.reference
    explicit = select(pair, a.features, (arm,) * 8)
    legacy = select(pair, a.features, (arm,) * 8, gradient_factors=None,
                    labeled_probabilities=b.probabilities, labeled_embeddings=b.features)
    assert explicit.ids == legacy.ids
    np.testing.assert_allclose(explicit.scores, legacy.scores, atol=1e-13, rtol=1e-9)


@pytest.mark.parametrize('arms', [(DIV, BAL, FISH) * 2, (BAL,) * 8, (DIV,) * 8])
def test_no_duplicate_full_or_partial_budget_and_replay(arms):
    pair, geom = inputs()
    a = select(pair, geom, arms)
    b = select(pair, geom, arms)
    assert len(a) == len(arms) == len(set(a.ids))
    assert a.ids == b.ids and a.metadata == b.metadata
    np.testing.assert_array_equal(a.scores, b.scores)


def test_zero_gradient_is_zero_and_canonical_remaining_ties():
    pair, geom = inputs(zero=True)
    a = select(pair, geom, (BAL, FISH, FISH, FISH, FISH, FISH, FISH, FISH))
    first = a.indices[0]
    assert a.indices[1:].tolist() == [i for i in range(len(geom)) if i != first]
    np.testing.assert_array_equal(a.scores[1:], 0.)


def test_depleted_shortlist_and_reserved_exploration_still_fill():
    pair, geom = inputs(zero=True)
    # Fisher takes all but one candidate, and the final diversity or balanced
    # pull must use the only remaining row regardless of its shortlist/reserve.
    for arm in (DIV, BAL):
        a = select(pair, geom, (FISH,) * 7 + (arm,),
                   batch_policy=BatchAcquisitionConfig(shortlist_multiplier=1., exploration_fraction=1.))
        assert a.indices.tolist() == list(range(8))
        assert a.metadata['arm_assignments'][-1] == arm


@pytest.mark.parametrize('change', ['ids', 'probabilities', 'legacy', 'bias', 'unknown', 'over_budget'])
def test_reject_incompatible_explicit_inputs(change):
    pair, geom = inputs()
    a, b = pair.candidate, pair.reference
    kwargs = {}
    arms = (FISH,)
    if change == 'ids':
        kwargs['object_ids'] = a.object_ids[::-1]
    elif change == 'probabilities':
        kwargs['predictions'] = ClassificationPredictions(a.probabilities[:, ::-1], 'probabilities')
    elif change == 'legacy':
        kwargs['labeled_embeddings'] = b.features
    elif change == 'bias':
        kwargs['gradient_factors'] = replace(pair, candidate=replace(a, include_bias=False),
                                             reference=replace(b, include_bias=False))
    elif change == 'unknown':
        arms = ('unknown',)
    else:
        arms = (FISH,) * 9
    with pytest.raises(ValueError):
        select(pair, geom, arms, **kwargs)
