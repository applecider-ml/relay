# Experimental BatchBALD (Task 2D.3)

Independent NumPy implementation of the objective of Kirsch, van Amersfoort & Gal (2019), [BatchBALD](https://arxiv.org/abs/1906.08158). The [authors' implementation](https://github.com/BlackHC/batchbald_redux) was inspected as a reference; no code or dependency is bundled from it. The optional exact comparison test uses the installed library if available. No registry or deployment changes. No claim of production compatibility.

Input is the same N×T×C coherent categorical predictive draws as `BALDInput`, with ordered candidate IDs. The caller must validate observation/model/sampler/draw provenance. Row values cannot certify coherence. The selector excludes pending/labeled/excluded objects before computing the objective, does not mutate pool state, and returns conditional marginal gains in nats. Scores supplied to `select()` must come from the matching `BALDScorer`. Ties within 1e-12 nats use input order. For k=1 this is BALD (up to numerical tolerance). No use of historical references or actual labels. All draws equally weighted; conditional independence of labels given the sampled model assumed.

For selected set B, evaluate I(Y_i;theta|Y_B) = E_{Y_B}[H(sum_t w_t p_i,t) - sum_t w_t H(p_i,t)], where w is the posterior over the shared finite draws after conditioning on a hypothetical joint label. Exact joint label enumeration is used while C^|B| <= exact_limit. Otherwise draw joint labels from the finite predictive mixture and integrate the next label analytically, calculating posterior weights using log likelihoods. Fresh samples per greedy step, shared across every candidate at that step. This conditional estimator has the same exact expectation as the original joint-entropy objective difference, but is not the identical finite-sample estimator in batchbald-redux. It remains nonnegative apart from roundoff. Sampled greedy maximization has estimation/selection error; the sum of sampled marginal gains is not a certified joint MI estimate. The finite-posterior true joint MI is at most log(T).

Defaults: seed=135, exact_limit=4096 selected-set states, entropy_samples=2048, chunk_size=16. With eight classes steps 1–5 use exact enumeration (up to 4096 selected-set states), step 6 onward sampled. These are engineering starting points, not converged choices. Memory of dominant mixture arrays scales with chunk_size × max(exact_limit, entropy_samples) × C; arithmetic grows with candidate count, budget, state/sample count and T. NumPy CPU-only prototype; no performance promises. No silent fallback to top-k BALD. Additional numerical and scientific scaling validation (T=20/50/100, sample counts, runtime, rank stability) required before capability enablement.

Usage (after source overlay):

```python
from al_pipeline.core.scoring.bald import BALDInput, BALDScorer
from al_pipeline.core.advanced_acquisition.batchbald import BatchBALDSelector
from al_pipeline.core.pool import Pool

data = BALDInput(draws)  # N x T x C
scores = BALDScorer().score(data)
selection = BatchBALDSelector(data, ids, seed=135).select(
    ids=ids, scores=scores, k=budget, pool=Pool(unlabeled_ids=ids))
```

Run `pytest -q tests/core/test_batchbald_numeric.py tests/core/test_batchbald_integration.py`. Optional exact external comparison skips when dependency is missing. No automatic installation. No private model/data products included.
