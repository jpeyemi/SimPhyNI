import numpy as np
import pandas as pd
import pytest
from ete3 import Tree

from simphyni import build_sim_params
from simphyni.Simulation.fastsim import run_anchored, sim_bit_fast, unpack_u8
from simphyni.Simulation.simulation import iqr_branch_cap


# ==========================================
# 1. FIXTURES
# ==========================================

@pytest.fixture
def simple_tree():
    """
    Root
    |-- C (Leaf, dist=4.0)
    \\-- Internal_1 (dist=1.0)
        |-- Internal_2 (dist=1.0)
        |   |-- A (Leaf, dist=1.0)
        |   \\-- B (Leaf, dist=1.0)
        \\-- D (Leaf, dist=2.0)
    """
    return Tree("(((A:1.0,B:1.0)Internal_2:1.0,D:2.0)Internal_1:1.0,C:4.0);", format=1)


@pytest.fixture
def trait_params():
    """
    0. 'FastFlip':   high gain, high loss.
    1. 'Conserved':  root=1, no gains or losses (never changes).
    2. 'Impossible': root=0, no gains (never appears).
    3. 'Vulnerable': root=1, huge loss rate (lost almost everywhere).
    """
    df = pd.DataFrame({
        'gains':        [0.5, 0.0, 0.0, 0.0],
        'losses':       [0.5, 0.0, 0.0, 10000.0],
        'gain_subsize': [1.0, 1.0, 1.0, 1.0],
        'loss_subsize': [1.0, 1.0, 1.0, 1.0],
        'root_state':   [0,   1,   0,   1],
    })
    df.index = ['FastFlip', 'Conserved', 'Impossible', 'Vulnerable']
    return df


def _tips(tree, params, trials=64, seed=0):
    """(n_tips, n_traits, trials) 0/1 simulated tip states, tips in tree leaf order."""
    return unpack_u8(sim_bit_fast(tree, params, trials, seed=seed), trials)


# ==========================================
# 2. SIMULATION INVARIANTS (sim_bit_fast)
# ==========================================

def test_invariant_impossible_trait(simple_tree, trait_params):
    """Gain=0, root=0: the trait never appears."""
    assert _tips(simple_tree, trait_params)[:, 2].sum() == 0


def test_invariant_conserved_trait(simple_tree, trait_params):
    """Root=1, gain=loss=0: present at every tip in every replicate."""
    assert _tips(simple_tree, trait_params)[:, 1].all()


def test_invariant_vulnerable_trait(simple_tree, trait_params):
    """Root=1 with a huge loss rate: lost at (almost) every tip."""
    assert _tips(simple_tree, trait_params)[:, 3].mean() < 0.01


def test_output_shape_and_partial_word(simple_tree, trait_params):
    L = sim_bit_fast(simple_tree, trait_params, 100, seed=1)
    assert L.shape == (4, 4, 2) and L.dtype == np.uint64
    # bits beyond the requested replicates stay zero
    bits = np.unpackbits(L.view(np.uint8), axis=-1, bitorder="little")
    assert bits[:, :, 100:].sum() == 0


def test_seed_reproducible(simple_tree, trait_params):
    a = sim_bit_fast(simple_tree, trait_params, 256, seed=3)
    b = sim_bit_fast(simple_tree, trait_params, 256, seed=3)
    c = sim_bit_fast(simple_tree, trait_params, 256, seed=4)
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_exact_transition_probability_and_independence(trait_params):
    """Star tree, gain rate ln 2, branch length 1: P(tip=1) = 1 - e^{-ln 2} = 0.5,
    and the 64 replicates in a word are independent."""
    n_leaves = 2000
    tree = Tree("(" + ",".join(f"L{i}:1.0" for i in range(n_leaves)) + ")Root;", format=1)
    tp = trait_params.iloc[[0]].copy()
    tp[['gains', 'losses', 'gain_subsize', 'root_state']] = [np.log(2), 0.0, 1.0, 0]
    X = _tips(tree, tp, trials=64)[:, 0, :].astype(int)
    assert 0.48 < X.mean() < 0.52
    corr = np.corrcoef(X, rowvar=False)
    np.fill_diagonal(corr, 0)
    assert np.abs(corr).max() < 0.15


def test_two_state_stationary_frequency():
    """On a long branch the tip frequency approaches gain / (gain + loss)."""
    tree = Tree("(" + ",".join(f"L{i}:50.0" for i in range(500)) + ")Root;", format=1)
    tp = pd.DataFrame({'gains': [1.0], 'losses': [3.0], 'gain_subsize': [1.0],
                       'loss_subsize': [1.0], 'root_state': [0]}, index=['g'])
    assert abs(_tips(tree, tp, trials=128)[:, 0].mean() - 0.25) < 0.02


def test_eligibility_blocks_events(simple_tree, trait_params):
    """elig = 0 on every branch: tips keep the root state."""
    tp = trait_params.iloc[[0]]
    n_nodes = len(list(simple_tree.traverse()))
    L = sim_bit_fast(simple_tree, tp, 64, seed=0, elig=np.zeros((1, n_nodes)))
    assert unpack_u8(L, 64).sum() == 0


# ==========================================
# 3. run_anchored (end to end, small)
# ==========================================

def test_run_anchored_detects_identical_traits_and_is_seeded():
    import random
    random.seed(1)
    t = Tree()
    t.populate(80, random_branches=True)
    rng = np.random.default_rng(0)
    x = (rng.random(80) < 0.4).astype(float)
    obs = np.column_stack([x, x, (rng.random(80) < 0.4).astype(float)])
    tp = pd.DataFrame({'gains': 5.0, 'losses': 5.0, 'gain_subsize': 10.0, 'loss_subsize': 10.0,
                       'root_state': 0}, index=list('abc'))
    pairs = np.array([[0, 1], [0, 2]])
    r1 = run_anchored(t, tp, pairs, obs, branch_cap=iqr_branch_cap(t), seed=5)
    r2 = run_anchored(t, tp, pairs, obs, branch_cap=iqr_branch_cap(t), seed=5)
    pd.testing.assert_frame_equal(r1, r2)
    assert r1.loc[0, 'p-value'] < 1e-3 and r1.loc[0, 'direction'] == 1
    assert bool(r1.loc[0, 'refined'])
    assert r1['p-value'].between(0, 1).all()


# ==========================================
# 4. build_sim_params (FLOW)
# ==========================================

@pytest.fixture
def acr_df():
    """One row of the ACR CSV written by run_ancestral_reconstruction.py."""
    return pd.DataFrame({
        "gene": ["T1"],
        "gains": [2.0], "losses": [1.0], "count": [7], "root_state": [0],
        "gains_flow": [1.5], "losses_flow": [0.8],
        "gain_subsize_marginal": [4.0], "loss_subsize_marginal": [3.0],
        "dist_marginal": [0.4], "loss_dist_marginal": [np.inf],
        "root_prob": [0.7],
    })


def test_build_sim_params_flow_columns(acr_df):
    out = build_sim_params(acr_df, counting="FLOW", subsize="ORIGINAL")
    row = out.iloc[0]
    assert row["gene"] == "T1"
    assert row["gains"] == pytest.approx(1.5) and row["losses"] == pytest.approx(0.8)
    assert row["gain_subsize"] == pytest.approx(4.0) and row["loss_subsize"] == pytest.approx(3.0)
    assert row["dist"] == pytest.approx(0.4)
    assert row["loss_dist"] == pytest.approx(0.0)          # inf -> 0
    assert row["root_state"] == 1 and row["root_prob"] == pytest.approx(0.7)
    assert (row["_raw_gains"], row["_raw_losses"], row["_raw_count"]) == (2.0, 1.0, 7)


def test_build_sim_params_defaults_are_flow(acr_df):
    pd.testing.assert_frame_equal(build_sim_params(acr_df), build_sim_params(acr_df, "FLOW", "ORIGINAL"))


def test_build_sim_params_no_threshold_zeros_dist(acr_df):
    out = build_sim_params(acr_df, no_threshold=True)
    assert out["dist"].iloc[0] == 0.0 and out["loss_dist"].iloc[0] == 0.0


def test_build_sim_params_root_state_threshold(acr_df):
    acr_df["root_prob"] = [0.49]
    assert build_sim_params(acr_df)["root_state"].iloc[0] == 0


@pytest.mark.parametrize("counting,subsize", [("JOINT", "ORIGINAL"), ("FLOW", "THRESH")])
def test_build_sim_params_rejects_removed_methods(acr_df, counting, subsize):
    with pytest.raises(ValueError):
        build_sim_params(acr_df, counting=counting, subsize=subsize)


def test_build_sim_params_output_feeds_simulation(simple_tree, acr_df):
    out = build_sim_params(acr_df).set_index("gene")
    L = sim_bit_fast(simple_tree, out, 64, seed=0)
    assert L.shape == (4, 1, 1)
