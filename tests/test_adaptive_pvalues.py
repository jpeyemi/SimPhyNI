"""Tests for simphyni/Simulation/adaptive.py (Monte-Carlo / adaptive p-values)."""
import numpy as np
import pandas as pd
import pytest
from ete3 import Tree

from simphyni.Simulation.adaptive import (two_sided_p, cross_tail_counts, refine_pvalues,
                                          simulate_null, unpack_trials)
from simphyni.Simulation.pair_statistics import pair_statistics
from simphyni.Simulation.simulation import compres, sim_bit

LOR = pair_statistics._log_odds_ratio_statistic


def _lor1(x, y):
    return float(LOR(x[:, None], y[:, None])[0])


def _brute(A, B, obs, a_obs=None, b_obs=None):
    le = ge = 0
    vals = [_lor1(A[:, i], B[:, j]) for i in range(A.shape[1]) for j in range(B.shape[1])]
    if a_obs is not None:
        vals += [_lor1(a_obs, B[:, j]) for j in range(B.shape[1])]
        vals += [_lor1(A[:, i], b_obs) for i in range(A.shape[1])]
        vals += [_lor1(a_obs, b_obs)]
    v = np.array(vals)
    return int((v <= obs + 1e-9).sum()), int((v >= obs - 1e-9).sum()), v.size


def _tree(n, seed=0):
    rng = np.random.default_rng(seed)
    t = Tree()
    t.populate(n, random_branches=True, branch_range=(0.05, 1.0))
    for i, nd in enumerate(t.traverse("preorder")):
        if not nd.is_leaf():
            nd.name = f"N{i}"
        nd.dist = float(rng.uniform(0.05, 1.0)) if not nd.is_root() else 0.0
    return t


def _params(n_traits, seed=1):
    rng = np.random.default_rng(seed)
    g = rng.uniform(0.2, 3.0, n_traits)
    return pd.DataFrame({"gains": g, "losses": g * rng.uniform(0.5, 2.0, n_traits),
                         "dist": 0.0, "loss_dist": 0.0, "gain_subsize": 10.0, "loss_subsize": 10.0,
                         "root_state": rng.integers(0, 2, n_traits)},
                        index=[f"t{i}" for i in range(n_traits)])


# ---------------------------------------------------------------------------
# counting
# ---------------------------------------------------------------------------

def test_two_sided_p_formulas():
    assert two_sided_p(0, 10, 99) == pytest.approx(2 / 100)
    assert two_sided_p(50, 60, 99) == 1.0
    assert two_sided_p(1, 10, 100, includes_observed=True) == pytest.approx(2 / 100)
    p = two_sided_p([0, 1], [5, 5], [99, 100], [False, True])
    np.testing.assert_allclose(p, [0.02, 0.02])


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_cross_tail_counts_match_brute_force(seed):
    rng = np.random.default_rng(seed)
    n = 30
    A = rng.random((n, 9)) < rng.uniform(.1, .9)
    B = rng.random((n, 7)) < rng.uniform(.1, .9)
    a0, b0 = rng.random(n) < .4, rng.random(n) < .6
    obs = _lor1(a0, b0)
    assert cross_tail_counts(A, B, obs) == _brute(A, B, obs)
    assert cross_tail_counts(A, B, obs, a0, b0) == _brute(A, B, obs, a0, b0)
    # an observed value equal to a null value: ties count on both sides
    t = _lor1(A[:, 0], B[:, 0])
    le, ge, m = cross_tail_counts(A, B, t)
    assert (le, ge, m) == _brute(A, B, t) and le + ge > m


def test_process_batch_counts_match_brute_force():
    """n_le / n_ge from compres equal a loop over the trials x trials cross-pairings."""
    rng = np.random.default_rng(3)
    n, T, trials = 25, 4, 64
    X = rng.random((n, T, trials)) < rng.uniform(.15, .85, (1, T, 1))
    packed = np.packbits(X, axis=-1, bitorder="little").view(np.uint64)
    pairs = np.array([[0, 1], [2, 3], [1, 3]])
    obs_tr = rng.random((n, T)) < .5
    obs = np.array([_lor1(obs_tr[:, a], obs_tr[:, b]) for a, b in pairs])
    obs[2] = _lor1(X[:, 1, 5], X[:, 3, 9])          # exact tie with a null value
    res = compres(packed, pairs, obs, batch_size=10, bits=trials, cores=1, seed=0)
    for k, (a, b) in enumerate(pairs):
        le, ge, m = _brute(X[:, a, :], X[:, b, :], obs[k])
        r = res.iloc[k]
        assert (int(r.n_le), int(r.n_ge), int(r.n_null)) == (le, ge, m)


def test_unpack_trials_roundtrip():
    rng = np.random.default_rng(4)
    X = rng.random((5, 3, 100)) < .5
    pad = np.pad(X, ((0, 0), (0, 0), (0, 28)))
    packed = np.packbits(pad, axis=-1, bitorder="little").view(np.uint64)
    np.testing.assert_array_equal(unpack_trials(packed, 100), X)


# ---------------------------------------------------------------------------
# validity under an exchangeable null
# ---------------------------------------------------------------------------

def _grid_p(A, B, a0, b0, N, full):
    obs = _lor1(a0, b0)
    if full:
        le, ge, m = cross_tail_counts(A, B, obs, a0, b0)
        return float(two_sided_p(le, ge, m, True))
    le, ge, m = cross_tail_counts(A, B, obs)
    return float(two_sided_p(le, ge, m))


def test_full_grid_valid_where_null_block_is_not():
    """When the statistic is driven by one trait (B fixed), the N x N null block
    reuses each A replicate N times: P(p at its floor) ~ 1/N, not 2/N^2.  The full
    (N+1)^2 grid stays valid."""
    rng = np.random.default_rng(5)
    n, N, M = 40, 12, 3000
    b = np.zeros(n, bool); b[:20] = True
    B = np.repeat(b[:, None], N, axis=1)
    pb, pf = [], []
    for _ in range(M):
        A = rng.random((n, N + 1)) < .5
        pb.append(_grid_p(A[:, 1:], B, A[:, 0], b, N, False))
        pf.append(_grid_p(A[:, 1:], B, A[:, 0], b, N, True))
    pb, pf = np.array(pb), np.array(pf)
    floor_b = 2 / (N * N + 1)
    assert (pb <= floor_b).mean() > 5 * floor_b                      # block: anticonservative
    for a in (0.2, 0.1, 0.05):
        assert (pf <= a).mean() <= a + 3 * np.sqrt(a / M)              # full grid: valid


def test_refine_pvalues_uniform_under_exchangeable_null():
    """End to end: observed traits are one more draw from the simulator, so they are
    exchangeable with the null; refine_pvalues must give P(p <= a) <= a."""
    tree = _tree(40)
    T = 60
    params = _params(T)
    X = simulate_null(tree, params, 65, seed=11, condition=None, emergence='none')  # tips x T x 65
    obs_tr, stage1 = X[:, :, 0], X[:, :, 1:]
    rng = np.random.default_rng(12)
    pairs_i = np.array([(i, j) for i in range(T) for j in range(i + 1, T)])
    pairs_i = pairs_i[rng.choice(len(pairs_i), 600, replace=False)]
    obs = np.array([_lor1(obs_tr[:, i], obs_tr[:, j]) for i, j in pairs_i])
    c = [cross_tail_counts(stage1[:, i], stage1[:, j], o) for (i, j), o in zip(pairs_i, obs)]
    le0, ge0, m0 = map(np.array, zip(*c))
    names = np.array(params.index)
    out = refine_pvalues(tree, params, names[pairs_i], obs, le0, ge0, m0, stages=(128, 256), h=8,
                         obs_traits=obs_tr, seed=13, verbose=False, condition=None, emergence='none')
    p = out.p_mc.to_numpy()
    assert np.all((p > 0) & (p <= 1))
    # pairs that already had h tail values keep their stage-1 p-value
    done = np.minimum(le0, ge0) >= 8
    assert np.all(out.stage.to_numpy()[done] == 0)
    np.testing.assert_allclose(p[done], two_sided_p(le0, ge0, m0)[done])
    refined = out.stage.to_numpy() > 0
    assert refined.any()
    np.testing.assert_array_equal(out.n_null.to_numpy()[out.stage.to_numpy() == 2], 257 ** 2)
    # pairs share traits, so allow for dependence with a generous tolerance
    for a in (0.5, 0.2, 0.05):
        assert (p <= a).mean() <= a + 4 * np.sqrt(a / len(p)) + 0.01


def test_refine_is_reproducible_with_seed():
    tree = _tree(20, seed=2)
    params = _params(6, seed=3)
    X = simulate_null(tree, params, 65, seed=1, condition=None, emergence='none')
    obs_tr = X[:, :, 0]
    pairs = np.array([["t0", "t1"], ["t2", "t3"], ["t4", "t5"]])
    obs = np.array([_lor1(obs_tr[:, 2 * k], obs_tr[:, 2 * k + 1]) for k in range(3)])
    z = np.zeros(3, int)
    kw = dict(stages=(64,), h=5, obs_traits=obs_tr, seed=7, verbose=False, condition=None,
              emergence='none')
    r1 = refine_pvalues(tree, params, pairs, obs, z, z, np.full(3, 4096), **kw)
    r2 = refine_pvalues(tree, params, pairs, obs, z, z, np.full(3, 4096), **kw)
    pd.testing.assert_frame_equal(r1, r2)
    assert np.all(r1.stage == 1) and np.all(r1.n_null == 65 ** 2)
