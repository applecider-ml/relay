"""Experimental finite-posterior BatchBALD, independent of model and survey.

Objective: Kirsch, van Amersfoort & Gal (2019), arXiv:1906.08158.
Exact conditional MI for small selected sets, otherwise a Monte Carlo
expectation over joint labels with the next label integrated analytically.
No external BatchBALD dependency, no model inference, no pool mutation.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np

RECIPE = "batchbald_conditional_mi_v1"


def _probabilities(value):
    p = np.asarray(value, dtype=np.float64)
    if p.ndim != 3 or p.shape[0] < 1 or min(p.shape[1:]) < 2:
        raise ValueError("Expected (N>=1, T>=2, C>=2) coherent probabilities")
    if not np.isfinite(p).all() or np.any(p < 0) or np.any(p > 1):
        raise ValueError("Invalid probabilities")
    sums = p.sum(axis=-1, keepdims=True)
    if not np.allclose(sums, 1, atol=1e-6, rtol=1e-6):
        raise ValueError("Probability rows must sum to one")
    return p / sums


def _entropy(p):
    logp = np.zeros_like(p)
    np.log(p, out=logp, where=p > 0)
    return -np.sum(p * logp, axis=-1)


def _exact_posterior(p, selected):
    """Return posterior weights over draws and mass of every possible joint label."""
    t = p.shape[1]
    joint = np.ones((1, t), dtype=np.float64)
    for i in selected:
        joint = (joint[:, None, :] * p[i].T[None, :, :]).reshape(-1, t)
    mass = joint.mean(axis=1)
    good = mass > 0
    mass = mass[good]
    if not np.isclose(mass.sum(), 1, atol=1e-10, rtol=1e-10):
        raise FloatingPointError("Exact joint probability mass lost")
    return joint[good] / (t * mass[:, None]), mass / mass.sum()


def _sampled_posterior(p, selected, samples, rng):
    """Draw joint labels from the mixture; posterior via log likelihoods.

    Shared latent draw for all selected labels in each sample. Sample fresh
    joint labels each greedy step; all candidate evaluations share them.
    """
    t = p.shape[1]
    latent = rng.integers(t, size=samples)
    ll = np.zeros((samples, t), dtype=np.float64)
    for i in selected:
        cdf = np.cumsum(p[i, latent], axis=1)
        cdf[:, -1] = 1.0
        labels = (rng.random((samples, 1)) >= cdf).sum(axis=1)
        with np.errstate(divide="ignore"):
            ll += np.log(p[i][:, labels].T)
    maximum = ll.max(axis=1, keepdims=True)
    if not np.isfinite(maximum).all():
        raise FloatingPointError("Sampled impossible joint label")
    w = np.exp(ll - maximum)
    w /= w.sum(axis=1, keepdims=True)
    return w, np.full(samples, 1.0 / samples)


def _gains(p, conditional_entropy, rows, w, mass, chunk):
    """E_{Y_B}[H(Y_i|Y_B) - E_{theta|Y_B} H(Y_i|theta)]."""
    out = np.empty(len(rows), dtype=np.float64)
    # Average posterior weights once; no S x chunk x T intermediate.
    mean_w = mass @ w
    for start in range(0, len(rows), chunk):
        ix = rows[start : start + chunk]
        pred = p[ix]
        # (S,T) @ (chunk,T,C) -> (chunk,S,C)
        mixture = w @ pred
        v = _entropy(mixture) @ mass - conditional_entropy[ix] @ mean_w
        if not np.isfinite(v).all() or np.any(v < -1e-10):
            raise FloatingPointError("Invalid conditional MI")
        out[start : start + len(ix)] = np.maximum(v, 0.0)
    return out


@dataclass(frozen=True)
class BatchBALDResult:
    indices: tuple[int, ...]
    marginal_gains: tuple[float, ...]
    modes: tuple[str, ...]


def greedy_batchbald(
    probabilities, budget, *, seed=135, exact_limit=4096, entropy_samples=2048, chunk_size=16
):
    """Select a batch from already eligible rows in their original order.

    exact_limit bounds the number of selected-set label states, not candidate
    count. Sampled marginal estimates are nonnegative conditional MI averages;
    their sum is NOT a separately validated joint MI estimate. The maximizer of
    noisy gains can be optimistic. Ties within 1e-12 nats use input order.
    """
    p = _probabilities(probabilities)
    for name, value, minimum in [
        ("budget", budget, 0),
        ("seed", seed, 0),
        ("exact_limit", exact_limit, 1),
        ("entropy_samples", entropy_samples, 1),
        ("chunk_size", chunk_size, 1),
    ]:
        if type(value) is not int or value < minimum:
            raise ValueError(f"Invalid {name}")
    if budget > len(p):
        raise ValueError("Budget exceeds eligible candidates")
    rng = np.random.default_rng(seed)
    cond = _entropy(p)
    selected, gains, modes = [], [], []
    available = np.ones(len(p), dtype=bool)
    states = 1
    for _ in range(budget):
        rows = np.flatnonzero(available)
        if states <= exact_limit:
            w, mass = _exact_posterior(p, selected)
            mode = "exact"
        else:
            w, mass = _sampled_posterior(p, selected, entropy_samples, rng)
            mode = "sampled"
        values = _gains(p, cond, rows, w, mass, chunk_size)
        best = int(np.flatnonzero(values >= values.max() - 1e-12)[0])
        idx = int(rows[best])
        selected.append(idx)
        gains.append(float(values[best]))
        modes.append(mode)
        available[idx] = False
        # Avoid unbounded integer exponentiation for large acquisition budgets.
        states = min(exact_limit + 1, states * p.shape[2])
    return BatchBALDResult(tuple(selected), tuple(gains), tuple(modes))


class BatchBALDSelector:
    """RELAY selector paired with the existing BALDScorer on the same BALDInput.

    The caller must establish coherent draw identities and product provenance.
    This numeric interface cannot prove shared model realizations on its own.
    """

    def __init__(
        self,
        data,
        candidate_ids,
        *,
        seed=135,
        exact_limit=4096,
        entropy_samples=2048,
        chunk_size=16,
    ):
        from al_pipeline.core.scoring.bald import BALDInput

        if not isinstance(data, BALDInput):
            raise TypeError("Expected BALDInput")
        self.ids = tuple(candidate_ids)
        if (
            len(self.ids) != len(data.probabilities)
            or any(not isinstance(x, str) or not x for x in self.ids)
            or len(set(self.ids)) != len(self.ids)
        ):
            raise ValueError("Candidate IDs must be unique, nonempty and aligned")
        self.data = BALDInput(np.array(data.probabilities, copy=True))
        self.data.probabilities.setflags(write=False)
        self.settings = dict(
            seed=seed,
            exact_limit=exact_limit,
            entropy_samples=entropy_samples,
            chunk_size=chunk_size,
        )

    def select(self, *, ids, scores, k, pool):
        from al_pipeline.core.scoring.bald import BALDScorer
        from al_pipeline.core.types import SelectionBatch

        if tuple(ids) != self.ids:
            raise ValueError("BatchBALD candidate row order mismatch")
        expected = BALDScorer().score(self.data)
        scores = np.asarray(scores, dtype=float)
        if scores.shape != expected.shape or not np.allclose(
            scores, expected, rtol=1e-6, atol=1e-10
        ):
            raise ValueError("BatchBALD requires matching BALD scores")
        eligible = pool.unlabeled_ids
        rows = np.array([i for i, x in enumerate(self.ids) if x in eligible], dtype=np.int64)
        if type(k) is not int or not 0 <= k <= len(rows):
            raise ValueError("Invalid acquisition budget")
        if k:
            result = greedy_batchbald(self.data.probabilities[rows], k, **self.settings)
        else:
            result = BatchBALDResult((), (), ())
        indices = rows[np.asarray(result.indices, dtype=np.int64)]
        return SelectionBatch(
            ids=[self.ids[i] for i in indices],
            indices=indices,
            scores=np.asarray(result.marginal_gains, dtype=float),
            metadata={
                "selector": "batchbald",
                "recipe": RECIPE,
                "experimental": True,
                "score_semantics": "conditional_mutual_information_nats",
                "entropy_modes": list(result.modes),
                "model_draws": self.data.probabilities.shape[1],
                **self.settings,
            },
        )
