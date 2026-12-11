import itertools
import numpy as np
import pytest
from al_pipeline.core.advanced_acquisition.batchbald import (
    greedy_batchbald,
    _exact_posterior,
    _sampled_posterior,
    _gains,
    _entropy,
)


def brute(p, rows):
    h = 0.0
    for labels in itertools.product(range(p.shape[-1]), repeat=len(rows)):
        v = np.ones(p.shape[1])
        for i, c in zip(rows, labels):
            v *= p[i, :, c]
        m = v.mean()
        if m > 0:
            h -= m * np.log(m)
    return h - sum(_entropy(p[i]).mean() for i in rows)


def fixture():
    return np.random.default_rng(814).dirichlet(np.ones(3) * 0.4, size=(9, 7))


def test_exact_matches_brute_greedy():
    p = fixture()
    result = greedy_batchbald(p, 4)
    chosen = []
    for i, g in zip(result.indices, result.marginal_gains):
        base = brute(p, chosen)
        expected = max((brute(p, chosen + [j]) - base, j) for j in range(len(p)) if j not in chosen)
        assert i == expected[1]
        assert abs(g - expected[0]) < 1e-12
        chosen.append(i)
    assert sum(result.marginal_gains) == pytest.approx(brute(p, chosen), abs=1e-12)
    assert sum(result.marginal_gains) <= np.log(p.shape[1]) + 1e-12


def test_redundant_predictions():
    p = np.eye(2)[[[0, 0, 1, 1], [0, 0, 1, 1], [0, 1, 0, 1]]]
    result = greedy_batchbald(p, 3)
    assert result.indices == (0, 2, 1)
    np.testing.assert_allclose(result.marginal_gains, [np.log(2), np.log(2), 0], atol=1e-12)


def test_first_equals_bald():
    p = fixture()
    scores = _entropy(p.mean(axis=1)) - _entropy(p).mean(axis=1)
    r = greedy_batchbald(p, 1)
    assert r.indices == (int(scores.argmax()),)
    assert r.marginal_gains[0] == pytest.approx(scores.max(), abs=1e-12)


def test_sampled_matches_exact_fixed_batch():
    p = fixture()
    rows = np.arange(3, 9)
    selected = [0, 1, 2]
    w, m = _exact_posterior(p, selected)
    exact = _gains(p, _entropy(p), rows, w, m, 2)
    w, m = _sampled_posterior(p, selected, 60000, np.random.default_rng(135))
    sampled = _gains(p, _entropy(p), rows, w, m, 2)
    print("sampled fixed-batch max abs error:", np.max(abs(exact - sampled)))
    np.testing.assert_allclose(sampled, exact, atol=0.006, rtol=0)


def test_sampled_repeat_and_chunking():
    p = fixture()
    kw = dict(exact_limit=1, entropy_samples=1024, seed=12)
    a = greedy_batchbald(p, 5, chunk_size=1, **kw)
    b = greedy_batchbald(p, 5, chunk_size=4, **kw)
    c = greedy_batchbald(p, 5, chunk_size=1, **kw)
    assert a == c and a.indices == b.indices
    np.testing.assert_allclose(a.marginal_gains, b.marginal_gains, atol=1e-12)
    assert a.modes == ("exact", "sampled", "sampled", "sampled", "sampled")


def test_long_selected_history_no_underflow():
    p = np.tile(np.array([[0.999999, 0.000001], [0.000001, 0.999999]])[None], (1200, 1, 1))
    w, m = _sampled_posterior(p, list(range(1199)), 128, np.random.default_rng(2))
    assert np.isfinite(w).all() and np.allclose(w.sum(1), 1)
    v = _gains(p, _entropy(p), [1199], w, m, 1)
    assert 0 <= v[0] < 1e-10


def test_deterministic_draws_and_zero_budget():
    p = np.tile(np.array([0.2, 0.3, 0.5]), (4, 5, 1))
    r = greedy_batchbald(p, 4, exact_limit=1)
    assert r.indices == (0, 1, 2, 3)
    np.testing.assert_allclose(r.marginal_gains, 0, atol=1e-12)
    assert greedy_batchbald(p, 0).indices == ()


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros((2, 2, 2)),
        np.full((2, 2, 2), np.nan),
        np.ones((2, 1, 2)) * 0.5,
        np.array([[[-0.1, 1.1], [0.5, 0.5]]]),
    ],
)
def test_bad_probabilities(bad):
    with pytest.raises(ValueError):
        greedy_batchbald(bad, 1)


@pytest.mark.parametrize(
    "kw",
    [
        {"budget": 10},
        {"budget": -1},
        {"budget": True},
        {"budget": 1, "entropy_samples": 0},
        {"budget": 1, "exact_limit": 0},
        {"budget": 1, "chunk_size": 0},
        {"budget": 1, "seed": -1},
    ],
)
def test_bad_settings(kw):
    with pytest.raises(ValueError):
        greedy_batchbald(fixture(), **kw)


def test_sampled_zero_probabilities():
    p = np.eye(2)[[[0, 0, 1, 1], [0, 0, 1, 1], [0, 1, 0, 1]]]
    r = greedy_batchbald(p, 3, exact_limit=1, entropy_samples=128)
    assert r.indices == (0, 2, 1)
    np.testing.assert_allclose(r.marginal_gains, [np.log(2), np.log(2), 0], atol=1e-12)
