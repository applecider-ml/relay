import numpy as np
import pytest
from al_pipeline.core.advanced_acquisition.batchbald import BatchBALDSelector, greedy_batchbald
from al_pipeline.core.scoring.bald import BALDInput, BALDScorer
from al_pipeline.core.pool import Pool


def setup():
    p = np.random.default_rng(814).dirichlet(np.ones(3) * 0.4, size=(9, 7))
    data = BALDInput(p)
    ids = tuple(f"x{i}" for i in range(len(p)))
    return p, data, ids, BALDScorer().score(data)


def test_selector_aligns_eligible_rows_and_preserves_pool():
    p, data, ids, scores = setup()
    pool = Pool(unlabeled_ids=ids[2:], pending_ids=[ids[0]], labeled_ids=[ids[1]])
    before = pool.unlabeled_ids
    selector = BatchBALDSelector(data, ids, exact_limit=1, entropy_samples=512)
    selected = selector.select(ids=ids, scores=scores, k=4, pool=pool)
    expected = greedy_batchbald(p[2:], 4, exact_limit=1, entropy_samples=512)
    assert tuple(selected.indices) == tuple(i + 2 for i in expected.indices)
    assert selected.ids == [ids[i + 2] for i in expected.indices]
    np.testing.assert_allclose(selected.scores, expected.marginal_gains)
    assert pool.unlabeled_ids == before
    assert pool.pending_ids == frozenset([ids[0]])
    assert selected.metadata["experimental"] is True
    retry = selector.select(ids=ids, scores=scores, k=4, pool=pool)
    assert retry.ids == selected.ids
    np.testing.assert_array_equal(retry.scores, selected.scores)


def test_selector_rejects_misalignment_and_bad_budget():
    _, data, ids, scores = setup()
    pool = Pool(unlabeled_ids=ids)
    s = BatchBALDSelector(data, ids)
    with pytest.raises(ValueError):
        BatchBALDSelector(data, ids[:-1] + (ids[0],))
    with pytest.raises(ValueError):
        s.select(ids=ids[::-1], scores=scores, k=1, pool=pool)
    with pytest.raises(ValueError):
        s.select(ids=ids, scores=scores + 1, k=1, pool=pool)
    with pytest.raises(ValueError):
        s.select(ids=ids, scores=scores, k=len(ids) + 1, pool=pool)
    assert s.select(ids=ids, scores=scores, k=0, pool=pool).ids == []


def test_optional_redux_exact_reference():
    # No automatic installation. Run only where the reference is available.
    torch = pytest.importorskip("torch")
    redux = pytest.importorskip("batchbald_redux.batchbald")
    p, _, _, _ = setup()
    ours = greedy_batchbald(p, 4, exact_limit=4096)
    ref = redux.get_batchbald_batch(
        torch.from_numpy(np.log(p)),
        batch_size=4,
        num_samples=4096,
        dtype=torch.float64,
        device=torch.device("cpu"),
    )
    assert tuple(ref.indices) == ours.indices
    np.testing.assert_allclose(ref.scores, np.cumsum(ours.marginal_gains), atol=1e-10, rtol=1e-9)
