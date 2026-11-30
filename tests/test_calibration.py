"""
Calibration regression tests for the statistics layer.

Tips are i.i.d. here (no phylogeny), so independent simulated traits form an
exact null: p-values must be ~Uniform(0, 1).
"""
import numpy as np
import pandas as pd
import pytest

from simphyni.Simulation.fastsim import anchored_scores


def _null_pvalues(n_pairs=400, n_tips=200, prev=0.3, trials=512, seed=0):
    """Anchored p-values of independent traits whose null is the true model."""
    rng = np.random.default_rng(seed)
    n_traits = 2 * n_pairs
    U = (rng.random((n_tips, n_traits, trials)) < prev).astype(np.uint8)
    obs = (rng.random((n_tips, n_traits)) < prev).astype(np.float32)
    pairs = np.arange(n_traits).reshape(n_pairs, 2)
    res = anchored_scores(U, obs, np.ones(n_tips, np.float32), pairs)
    return res["p-value"].to_numpy()


def test_pvalues_are_two_sided_and_calibrated():
    p = _null_pvalues()
    assert p.max() > 0.9, "two-sided p-values must range up to 1"
    assert p.min() >= 0 and p.max() <= 1
    # nominal 0.05: binomial sd ~0.011 at n=400; the max over both anchors is conservative
    assert np.mean(p < 0.05) < 0.085
    assert np.mean(p < 0.20) < 0.27


@pytest.mark.parametrize("vars_,targets,expected", [
    (list("abcd"), list("abcd"), 6),          # all-vs-all: n(n-1)/2
    (list("ab"), list("cde"), 6),             # one-vs-rest, disjoint
    (list("abc"), list("bcde"), 3 * 4 - 2 - 1),  # overlap {b, c}: {b,c} counted once
])
def test_count_unique_pairs(vars_, targets, expected):
    from simphyni import TreeSimulator
    assert TreeSimulator.count_unique_pairs(vars_, targets) == expected
    brute = {frozenset((a, b)) for a in vars_ for b in targets if a != b}
    assert len(brute) == expected


def test_total_tests_matches_enumerated_pairs_all_vs_all():
    from ete3 import Tree
    from simphyni import TreeSimulator
    rng = np.random.default_rng(0)
    t = Tree()
    t.populate(30, random_branches=True)
    leaves = t.get_leaf_names()
    obs = pd.DataFrame((rng.random((30, 6)) < 0.4).astype(float), index=leaves,
                       columns=[f"g{i}" for i in range(6)])
    params = pd.DataFrame({"gene": obs.columns, "gains": 1.0, "losses": 1.0, "dist": 0.0,
                           "loss_dist": 0.0, "gain_subsize": 1.0, "loss_subsize": 1.0,
                           "root_state": 0})
    sim = TreeSimulator(t.write(format=1), params, obs)
    sim.initialize_simulation_parameters(pre_filter=False)
    assert sim.total_tests == len(sim.pairs) == 15


def test_flag_prevalence_gate_uses_number_of_tips():
    from simphyni.Simulation.simulation import flag_uncalibratable_traits
    n = 200
    params = pd.DataFrame({
        "gene": [f"g{i}" for i in range(n)],
        "gains": 1.0, "losses": 0.0,
        "gain_subsize": np.r_[np.full(n - 1, 1.0), 1e4],   # one extreme asymmetry
        "loss_subsize": 1.0,
        "_raw_gains": 1.0, "_raw_losses": 0.0,
        "_raw_count": np.r_[np.full(n - 1, 45.0), 40.0],   # 40/100 tips = 40 % prevalence
    })
    # With 100 tips the extreme trait is at 40 % prevalence -> eligible -> flagged
    flagged = flag_uncalibratable_traits(params, n_tips=100)
    assert f"g{n-1}" in set(flagged["gene"])
    # The old max-count proxy (40/45 = 89 %) wrongly exempts it
    assert f"g{n-1}" not in set(flag_uncalibratable_traits(params)["gene"])


def test_flagged_pairs_are_kept_and_marked_by_default(monkeypatch):
    from ete3 import Tree
    import simphyni.Simulation.tree_simulator as ts
    from simphyni import TreeSimulator
    rng = np.random.default_rng(1)
    t = Tree()
    t.populate(40, random_branches=True)
    obs = pd.DataFrame((rng.random((40, 4)) < 0.4).astype(float), index=t.get_leaf_names(),
                       columns=list("abcd"))
    params = pd.DataFrame({"gene": list("abcd"), "gains": 2.0, "losses": 2.0, "dist": 0.0,
                           "loss_dist": 0.0, "gain_subsize": 1.0, "loss_subsize": 1.0,
                           "root_state": 0})
    monkeypatch.setattr(ts, "flag_uncalibratable_traits",
                        lambda p, **kw: pd.DataFrame({"gene": ["a"]}))
    sim = TreeSimulator(t.write(format=1), params, obs)
    sim.initialize_simulation_parameters(pre_filter=False)
    sim.run_simulation(cores=1)
    res = sim.get_results()
    assert len(res) == 6
    involves_a = (res["T1"] == "a") | (res["T2"] == "a")
    assert (~res.loc[involves_a, "null_calibrated"]).all()
    assert res.loc[~involves_a, "null_calibrated"].all()


def _small_sim(seed, cores=2, **kw):
    from ete3 import Tree
    from simphyni import TreeSimulator
    import random
    random.seed(7)                      # ete3.populate uses the stdlib RNG
    rng = np.random.default_rng(7)
    t = Tree()
    t.populate(50, random_branches=True)
    obs = pd.DataFrame((rng.random((50, 5)) < 0.4).astype(float), index=t.get_leaf_names(),
                       columns=list("abcde"))
    params = pd.DataFrame({"gene": list("abcde"), "gains": 3.0, "losses": 3.0, "dist": 0.0,
                           "loss_dist": 0.0, "gain_subsize": 1.0, "loss_subsize": 1.0,
                           "root_state": 0})
    sim = TreeSimulator(t.write(format=1), params, obs)
    sim.initialize_simulation_parameters(pre_filter=False)
    sim.run_simulation(cores=cores, seed=seed, **kw)
    return sim.get_results().sort_values(["T1", "T2"]).reset_index(drop=True)


def test_seed_makes_results_reproducible():
    a, b, c = _small_sim(11), _small_sim(11, cores=1), _small_sim(12)
    pd.testing.assert_frame_equal(a, b)          # independent of worker count
    assert not np.allclose(a["pval_naive"], c["pval_naive"])


def _cherry_sim(threshold):
    from simphyni import TreeSimulator
    nwk = "((A:0,B:0)n1:0.1,(C:0.2,D:0.3)n2:0.1,E:0.5)root;"
    obs = pd.DataFrame({"g1": [1, 0, 1, 0, 1], "g2": [0, 1, 1, 0, 0]}, index=list("ABCDE")).astype(float)
    pm = pd.DataFrame({"gene": ["g1", "g2"], "gains": 1.0, "losses": 1.0, "dist": 0.0, "loss_dist": 0.0,
                       "gain_subsize": 1.0, "loss_subsize": 1.0, "root_state": 0})
    s = TreeSimulator(nwk, pm, obs)
    s.initialize_simulation_parameters(pre_filter=False, collapse_threshold=threshold)
    return s


def test_zero_length_cherries_are_not_collapsed_by_default():
    s = _cherry_sim(0.0)
    assert sorted(s.tree.get_leaf_names()) == list("ABCDE")
    assert s.obsdf_modified.loc["A", "g1"] == 1 and s.obsdf_modified.loc["B", "g2"] == 1
    assert list(s.obsdf_modified.index) == s.tree.get_leaf_names()


def test_positive_collapse_threshold_is_deterministic():
    results = set()
    junk = []
    for i in range(5):
        junk.append([object() for _ in range(5000 * i)])   # vary memory layout
        s = _cherry_sim(0.05)
        results.add((tuple(s.tree.get_leaf_names()), s.obsdf_modified.to_csv()))
    assert len(results) == 1
    leaves = next(iter(results))[0]
    assert "n1" in leaves and "A" not in leaves      # A,B merged into n1


def test_branch_cap_limits_events_on_long_branches():
    from ete3 import Tree
    from simphyni.Simulation.fastsim import sim_bit_fast, unpack_u8
    from simphyni.Simulation.simulation import iqr_branch_cap
    # star tree: 40 short tips and 1 very long tip
    t = Tree("(" + ",".join(f"s{i}:0.01" for i in range(40)) + ",L:100);", format=1)
    cap = iqr_branch_cap(t)
    assert cap < 100
    tp = pd.DataFrame({"gains": [1.0], "losses": [0.0], "gain_subsize": [10.0],
                       "loss_subsize": [10.0], "root_state": [0]}, index=["g"])
    li = [l.name for l in t].index("L")
    def frac_long(cap_):
        return unpack_u8(sim_bit_fast(t, tp, 640, branch_cap=cap_, seed=0), 640)[li, 0].mean()
    assert frac_long(None) > 0.99                      # uncapped: the long branch always flips
    assert frac_long(cap) < 0.5                        # capped: consistent with the denominator


def test_single_shared_clade_is_not_significant():
    """Two traits that each arose once, in the same clade, are weak evidence of
    association (paper Fig. 1a): the null must not call them significant."""
    from simphyni import TreeSimulator
    obs = pd.DataFrame({"x": [1, 1, 0, 0, 0, 0, 0, 0], "y": [1, 1, 0, 0, 0, 0, 0, 0]},
                       index=list("ABCDEFGH"), dtype=float)
    nwk = "((((A:1,B:1):1,(C:1,D:1):1):1,((E:1,F:1):1,(G:1,H:1):1):1));"
    pml = pd.DataFrame({"gene": ["x", "y"], "gains": 1.0, "losses": 0.0, "dist": 0.0, "loss_dist": 0.0,
                        "root_state": 0, "gain_subsize": 14.0, "loss_subsize": 14.0})
    def p(**kw):
        sim = TreeSimulator(nwk, pml, obs)
        sim.initialize_simulation_parameters(pre_filter=False)
        sim.run_simulation(cores=1, seed=4, **kw)
        return float(sim.get_results()["pval_naive"].iloc[0])
    assert p() > 0.05
