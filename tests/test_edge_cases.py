"""Regression tests for edge cases fixed in 3.0.1."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ete3 import Tree

from simphyni import TreeSimulator
from simphyni.Simulation.fastsim import anchored_scores, gpd_tail

SCRIPTS = Path(__file__).resolve().parents[1] / "simphyni" / "scripts"


# --- p-values: ties and the tail fit -------------------------------------------------------------

def test_replicates_identical_to_the_observed_pattern_count_as_ties():
    """Every replicate of the partner equals its observed pattern, so the null is a point mass at
    the observed statistic and p must be 1. Before 3.0.1 the float32 sums put the identical
    replicates ~1e-7 below the statistic and p came out at the 2/(N+1) floor."""
    rng = np.random.default_rng(3)
    n, N = 60, 256
    w = rng.uniform(0.2, 3.0, n).astype(np.float32)            # irregular phylogenetic weights
    obs = np.zeros((n, 2), np.float32)
    obs[rng.choice(n, 9, replace=False), 0] = 1
    obs[rng.choice(n, 12, replace=False), 1] = 1
    U = np.repeat(obs.astype(np.uint8)[:, :, None], N, axis=2)  # replicates == observed
    res = anchored_scores(U, obs, w, np.array([[0, 1]]))
    assert res["p-value"].iloc[0] == pytest.approx(1.0)


def test_tied_tail_keeps_the_monte_carlo_floor():
    """A discrete tail (all top replicates equal) has no shape to extrapolate from."""
    N = 512
    null = np.r_[np.zeros(400), np.ones(112)][None, :]
    assert gpd_tail(null, np.array([1.5]))[0] >= 1.0 / (N + 1)
    assert gpd_tail(np.zeros((1, N)), np.array([0.3]))[0] >= 1.0 / (N + 1)


def test_tail_still_extrapolates_a_continuous_null():
    null = np.random.default_rng(0).normal(size=(1, 512))
    assert gpd_tail(null, np.array([8.0]))[0] < 1.0 / 513


@pytest.mark.parametrize("N", [2, 5, 10, 11])
def test_tail_handles_few_replicates(N):
    null = np.random.default_rng(1).normal(size=(3, N))
    p = gpd_tail(null, np.array([5.0, 0.0, -5.0]))
    assert np.all((p > 0) & (p <= 1))


# --- trait names and empty results ---------------------------------------------------------------

def _pastml(genes):
    return pd.DataFrame({"gene": genes, "gains": 1.0, "losses": 1.0, "dist": 0.0, "loss_dist": 0.0,
                         "root_state": 0, "gain_subsize": 4.0, "loss_subsize": 4.0})


def test_numeric_trait_names_match_the_reconstruction(tmp_path):
    """Trait names like 1000, 1001 were read back from the reconstruction CSV as integers and
    every trait was dropped."""
    p = tmp_path / "acr.csv"
    _pastml(["1000", "1001"]).to_csv(p)
    obs = pd.DataFrame({"1000": [1, 0, 1, 0], "1001": [0, 1, 1, 0]}, index=list("ABCD"))
    sim = TreeSimulator("((A:1,B:1):1,(C:1,D:1):1);", str(p), obs)
    assert set(sim.pastml.index) == {"1000", "1001"}
    sim.initialize_simulation_parameters(pre_filter=False)
    assert {str(x) for x in np.unique(sim.pairs)} <= set(sim.pastml.index)


def test_no_testable_pairs_writes_empty_tables(tmp_path):
    obs = pd.DataFrame({"G1": [1, 0, 1, 0]}, index=list("ABCD"))
    sim = TreeSimulator("((A:1,B:1):1,(C:1,D:1):1);", _pastml(["G1"]), obs)
    sim.initialize_simulation_parameters(pre_filter=False)
    sim.run_simulation()
    paths = sim.write_outputs(tmp_path)
    long, compact, traits = (pd.read_csv(paths[k]) for k in ("results_long", "results", "traits"))
    assert len(long) == len(compact) == len(traits) == 0
    assert list(compact.columns) == TreeSimulator.COMPACT_COLUMNS


# --- trait-table reformatting --------------------------------------------------------------------

def test_reformat_keeps_names_and_uses_the_documented_threshold(tmp_path):
    from simphyni.scripts.reformat_csv import reformat_columns
    names = ["gene,with,comma", "gene with space", "a.b", "a_b", "génè", "блок"]
    vals = np.array([[1, 0, 1, 0, 1, 0], [0, 1, 1, 0, 0, 1], [1, 1, 0, 0, 1, 0],
                     [0, 0, 1, 1, 0, 1], [1, 0, 0, 1, 1, 0], [0.3, 0.5, 0.6, 1, 0, 1]]).T
    df = pd.DataFrame(vals, index=list("ABCDEF"), columns=names)
    src, out = tmp_path / "t.csv", tmp_path / "t.parquet"
    df.to_csv(src)
    reformat_columns(str(src), str(out), 0.0, 1.0)
    got = pd.read_parquet(out)
    assert list(got.columns) == names
    assert got["блок"].tolist() == [0.0, 0.0, 1.0, 1.0, 0.0, 1.0]   # 0.3, 0.5 -> 0; 0.6 -> 1


def test_reformat_stops_clearly_when_fewer_than_two_traits_pass(tmp_path):
    from simphyni.scripts.reformat_csv import reformat_columns
    df = pd.DataFrame({"g1": [1, 1, 1, 1], "g2": [1, 1, 1, 0]}, index=list("ABCD"))
    df.to_csv(tmp_path / "t.csv")
    with pytest.raises(SystemExit, match="prevalence filter"):
        reformat_columns(str(tmp_path / "t.csv"), str(tmp_path / "o.parquet"), 0.05, 0.5)


# --- ancestral reconstruction on the tips that have data -----------------------------------------

def _acr(tree_path, traits_path, out):
    subprocess.run([sys.executable, str(SCRIPTS / "run_ancestral_reconstruction.py"),
                    "--inputs_file", str(traits_path), "--tree_file", str(tree_path),
                    "--output_csv", str(out)], check=True, capture_output=True)
    return pd.read_csv(out).set_index("gene").sort_index()


def test_tree_tips_without_data_do_not_change_the_reconstruction(tmp_path):
    """Tips missing from the trait table are pruned before the reconstruction, as the simulation
    prunes them; keeping them as unknown tips biased the gain/loss rates."""
    import random
    random.seed(4)
    t = Tree()
    t.populate(60, random_branches=True)
    leaves = t.get_leaf_names()
    keep = leaves[:30]
    rng = np.random.default_rng(4)
    df = pd.DataFrame((rng.random((30, 5)) < 0.4).astype(int), index=keep,
                      columns=[f"g{i}" for i in range(5)])
    df.to_csv(tmp_path / "traits.csv")
    t.write(outfile=str(tmp_path / "full.nwk"), format=1, dist_formatter="%0.17g")
    pruned = t.copy()
    pruned.prune(keep, preserve_branch_length=True)
    pruned.write(outfile=str(tmp_path / "pruned.nwk"), format=1, dist_formatter="%0.17g")
    full = _acr(tmp_path / "full.nwk", tmp_path / "traits.csv", tmp_path / "a.csv")
    ref = _acr(tmp_path / "pruned.nwk", tmp_path / "traits.csv", tmp_path / "b.csv")
    cols = ["gains_flow", "losses_flow", "gain_subsize_marginal", "loss_subsize_marginal"]
    np.testing.assert_allclose(full[cols].to_numpy(), ref[cols].to_numpy(), rtol=1e-6, atol=1e-9)
