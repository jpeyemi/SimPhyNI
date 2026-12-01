"""
Unit tests for simphyni/scripts/run_ancestral_reconstruction.py

Tests cover:
  - label_internal_nodes, compute_branch_upper_bound
  - _vectorized_stats  (exact formulas for every output column, from hand-set
    joint states and marginal probabilities)
  - fast_acr core algorithm (fast_binary_acr)
  - reconstruct_chunk_fast and the command-line script (output columns)
"""

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from ete3 import Tree

from simphyni.scripts.run_ancestral_reconstruction import (
    OUTPUT_COLUMNS,
    _vectorized_stats,
    compute_branch_upper_bound,
    label_internal_nodes,
    reconstruct_chunk_fast,
)

_REPO = Path(__file__).resolve().parent.parent
_scripts = str(_REPO / "simphyni" / "scripts")
if _scripts not in sys.path:
    sys.path.insert(0, _scripts)

from fast_binary_acr import (  # noqa: E402
    build_obs_matrix,
    build_tree_arrays,
    fast_acr,
    marginal_probs_df,
)


# ===========================================================================
# Fixtures and helpers
# ===========================================================================

@pytest.fixture
def tiny_tree():
    """Star tree: Root → A (bl=1), B (bl=2), C (bl=3)."""
    return Tree("(A:1.0,B:2.0,C:3.0)Root;", format=1)


def _stats(tree, p1=None, joint=None, upper_bound=10.0, count=0):
    """Run _vectorized_stats on one trait with hand-set node values.

    p1    : {node_name: P(node=1)} for the marginal reconstruction (default 0)
    joint : {node_name: state} for the joint reconstruction (default 0)
    """
    label_internal_nodes(tree)
    ta = build_tree_arrays(tree)
    p1 = p1 or {}
    joint = joint or {}
    result = SimpleNamespace(
        marginal_p1=np.array([[p1.get(n, 0.0) for n in ta.node_names]], dtype=float),
        joint_states=np.array([[joint.get(n, 0) for n in ta.node_names]], dtype=np.int8),
    )
    return _vectorized_stats(ta, result, ["T"], {"T": count}, upper_bound)[0]


# ===========================================================================
# label_internal_nodes / compute_branch_upper_bound
# ===========================================================================

def test_label_internal_nodes_names_unnamed_nodes():
    t = Tree("((A:1,B:1):1,C:2);")
    label_internal_nodes(t)
    names = [n.name for n in t.traverse() if not n.is_leaf()]
    assert all(name.startswith("N") for name in names)
    assert len(set(names)) == len(names)


def test_label_internal_nodes_preserves_named_nodes():
    t = Tree("((A:1,B:1)MyInternal:1,C:2)MyRoot;", format=1)
    label_internal_nodes(t)
    assert t.name == "MyRoot"
    assert len([n for n in t.traverse() if n.name == "MyInternal"]) == 1


def test_compute_branch_upper_bound_finite_positive(tiny_tree):
    ub = compute_branch_upper_bound(tiny_tree)
    assert np.isfinite(ub) and ub > 0


def test_compute_branch_upper_bound_single_branch():
    assert np.isfinite(compute_branch_upper_bound(Tree("(A:1.0);")))


def test_compute_branch_upper_bound_formula():
    """10 ** (Q3 + 0.5 IQR) of the log10 branch lengths."""
    t = Tree("((A:1,B:10):100,(C:1000,D:1):1);", format=1)
    log_bl = np.log10([1, 10, 100, 1000, 1, 1])
    q1, q3 = np.percentile(log_bl, [25, 75])
    assert compute_branch_upper_bound(t) == pytest.approx(10 ** (q3 + 0.5 * (q3 - q1)))


# ===========================================================================
# _vectorized_stats — joint reconstruction (gains, losses, root_state)
# ===========================================================================

def test_joint_no_changes(tiny_tree):
    r = _stats(tiny_tree)
    assert r["gains"] == 0 and r["losses"] == 0 and r["root_state"] == 0


def test_joint_single_gain(tiny_tree):
    r = _stats(tiny_tree, joint={"A": 1})
    assert r["gains"] == 1 and r["losses"] == 0 and r["root_state"] == 0


def test_joint_all_present(tiny_tree):
    r = _stats(tiny_tree, joint={n: 1 for n in ("Root", "A", "B", "C")})
    assert r["root_state"] == 1 and r["losses"] == 0 and r["gains"] == 0


def test_joint_counts_one_event_per_parent():
    """Gains/losses are counted per parent node: two children gaining under the same
    state-0 parent count as one gain."""
    t = Tree("((A:1,B:1)X:1,(C:1,D:1)Y:1)Root;", format=1)
    r = _stats(t, joint={"A": 1, "B": 1, "Y": 1, "C": 1})
    assert r["gains"] == 2          # X → {A, B} and Root → Y
    assert r["losses"] == 1         # Y → D


def test_count_column_passthrough(tiny_tree):
    assert _stats(tiny_tree, count=7)["count"] == 7


# ===========================================================================
# _vectorized_stats — marginal reconstruction (FLOW, subsizes, depths, root)
# ===========================================================================

def test_flow_gain_exact(tiny_tree):
    """gains_flow = Σ max(0, P(child=1) − P(parent=1))."""
    r = _stats(tiny_tree, p1={"Root": 0.1, "A": 0.9, "B": 0.3, "C": 0.5})
    assert r["gains_flow"] == pytest.approx(0.8 + 0.2 + 0.4, abs=1e-9)


def test_flow_loss_exact(tiny_tree):
    """losses_flow = Σ max(0, P(parent=1) − P(child=1))."""
    r = _stats(tiny_tree, p1={"Root": 0.8, "A": 0.1, "B": 0.9, "C": 0.6})
    assert r["losses_flow"] == pytest.approx(0.7 + 0.0 + 0.2, abs=1e-9)


def test_flow_zero_when_flat(tiny_tree):
    r = _stats(tiny_tree, p1={n: 0.4 for n in ("Root", "A", "B", "C")})
    assert r["gains_flow"] == pytest.approx(0.0, abs=1e-12)
    assert r["losses_flow"] == pytest.approx(0.0, abs=1e-12)


def test_gain_subsize_exact(tiny_tree):
    """gain_subsize_marginal = Σ P(parent=0) × min(bl, upper_bound)."""
    r = _stats(tiny_tree, p1={"Root": 0.2, "A": 0.7, "B": 0.4, "C": 0.6}, upper_bound=10.0)
    assert r["gain_subsize_marginal"] == pytest.approx(0.8 * (1 + 2 + 3), abs=1e-9)
    assert r["loss_subsize_marginal"] == pytest.approx(0.2 * (1 + 2 + 3), abs=1e-9)


def test_subsize_branch_cap(tiny_tree):
    """Branch lengths above upper_bound are capped (C: 3 → 2.5)."""
    r = _stats(tiny_tree, p1={"Root": 0.0}, upper_bound=2.5)
    assert r["gain_subsize_marginal"] == pytest.approx(1 + 2 + 2.5, abs=1e-9)


def test_subsize_uses_parent_state():
    """The subsize weight comes from the parent: Root(P1=0) → Leaf(P1=0.9) is fully
    gain-eligible."""
    r = _stats(Tree("(Leaf:1.0)Root;", format=1), p1={"Leaf": 0.9})
    assert r["gain_subsize_marginal"] == pytest.approx(1.0, abs=1e-9)
    assert r["loss_subsize_marginal"] == pytest.approx(0.0, abs=1e-9)


def test_dist_marginal_exact():
    """dist_marginal = min root distance of nodes with P(1) ≥ 0.5; loss_dist_marginal
    likewise for P(1) < 0.5 (the root itself is excluded)."""
    t = Tree("(A:2.0,B:4.0)Root;", format=1)
    r = _stats(t, p1={"Root": 0.1, "A": 0.3, "B": 0.8})
    assert r["dist_marginal"] == pytest.approx(4.0)
    assert r["loss_dist_marginal"] == pytest.approx(2.0)


def test_dist_marginal_nested():
    t = Tree("((B:2.0)Int:1.0,C:5.0)Root;", format=1)
    r = _stats(t, p1={"Int": 0.2, "B": 0.9, "C": 0.7})
    assert r["dist_marginal"] == pytest.approx(3.0)


def test_dist_marginal_inf_when_never_present(tiny_tree):
    r = _stats(tiny_tree, p1={"Root": 0.1, "A": 0.2})
    assert np.isinf(r["dist_marginal"])


def test_root_prob(tiny_tree):
    assert _stats(tiny_tree, p1={"Root": 0.37})["root_prob"] == pytest.approx(0.37)


def test_multiple_traits_are_independent(tiny_tree):
    """Stats for several traits at once equal the per-trait stats."""
    label_internal_nodes(tiny_tree)
    ta = build_tree_arrays(tiny_tree)
    rng = np.random.default_rng(0)
    P = rng.random((4, ta.n_nodes))
    J = (rng.random((4, ta.n_nodes)) > 0.5).astype(np.int8)
    names = [f"g{i}" for i in range(4)]
    sums = {g: i for i, g in enumerate(names)}
    rows = _vectorized_stats(ta, SimpleNamespace(marginal_p1=P, joint_states=J), names, sums, 2.5)
    for i, g in enumerate(names):
        one = _vectorized_stats(ta, SimpleNamespace(marginal_p1=P[i:i + 1], joint_states=J[i:i + 1]),
                                [g], sums, 2.5)[0]
        for col in OUTPUT_COLUMNS[1:]:
            assert rows[i][col] == pytest.approx(one[col]), col


# ===========================================================================
# Fast ACR — shared fixtures
# ===========================================================================

# 4-taxon balanced tree: two clades of two leaves each
_FAST_NEWICK = "((T1:1.0,T2:1.0)Int1:1.0,(T3:1.0,T4:1.0)Int2:1.0)Root:0.0;"
_FAST_TAXA   = ["T1", "T2", "T3", "T4"]
_FAST_TRAITS = {
    "gA": [1, 1, 0, 0],   # present in clade 1 only
    "gB": [0, 0, 1, 1],   # present in clade 2 only
    "gC": [1, 0, 1, 0],   # alternating
}


@pytest.fixture(scope="module")
def fast_tree():
    t = Tree(_FAST_NEWICK, format=1)
    label_internal_nodes(t)
    return t


@pytest.fixture(scope="module")
def fast_setup(fast_tree):
    """Return (ta, obs, trait_names, upper_bound) for fast ACR tests."""
    df  = pd.DataFrame(_FAST_TRAITS, index=_FAST_TAXA)
    ta  = build_tree_arrays(fast_tree)
    obs = build_obs_matrix(ta, df)
    ub  = compute_branch_upper_bound(fast_tree)
    return ta, obs, list(_FAST_TRAITS.keys()), ub


# ===========================================================================
# Fast ACR — core algorithm tests (TestFastACR)
# ===========================================================================

class TestFastACR:

    def test_build_tree_arrays_node_count(self, fast_tree):
        ta = build_tree_arrays(fast_tree)
        expected = len(list(fast_tree.traverse()))
        assert ta.n_nodes == expected
        assert len(ta.node_names) == expected

    def test_build_obs_matrix_shape(self, fast_setup):
        ta, obs, trait_names, _ = fast_setup
        assert obs.shape == (len(trait_names), ta.n_nodes)

    def test_fast_acr_ml_result_shape(self, fast_setup):
        ta, obs, trait_names, _ = fast_setup
        res = fast_acr(ta, obs, trait_names, mode="ml")
        assert len(res.trait_names) == len(trait_names)
        assert res.joint_states.shape == (len(trait_names), ta.n_nodes)

    def test_fast_acr_empirical_result_shape(self, fast_setup):
        ta, obs, trait_names, _ = fast_setup
        res = fast_acr(ta, obs, trait_names, mode="empirical")
        assert len(res.trait_names) == len(trait_names)

    def test_marginal_probs_sum_to_one(self, fast_setup):
        ta, obs, trait_names, _ = fast_setup
        res = fast_acr(ta, obs, trait_names, mode="ml")
        for t_idx in range(len(trait_names)):
            mp = marginal_probs_df(res, t_idx)
            row_sums = mp["0"].astype(float) + mp["1"].astype(float)
            assert np.allclose(row_sums, 1.0, atol=1e-6), (
                f"Marginal probs don't sum to 1 for trait {trait_names[t_idx]}"
            )

    def test_pi1_in_unit_interval(self, fast_setup):
        ta, obs, trait_names, _ = fast_setup
        for mode in ("ml", "empirical"):
            res = fast_acr(ta, obs, trait_names, mode=mode)
            assert np.all(res.pi1 >= 0.0) and np.all(res.pi1 <= 1.0), (
                f"pi1 out of [0,1] in {mode} mode"
            )

    def test_log_lh_finite(self, fast_setup):
        ta, obs, trait_names, _ = fast_setup
        res = fast_acr(ta, obs, trait_names, mode="ml")
        assert np.all(np.isfinite(res.log_lh)), "log_lh contains non-finite values"

    def test_joint_states_are_binary(self, fast_setup):
        ta, obs, trait_names, _ = fast_setup
        for mode in ("ml", "empirical"):
            res = fast_acr(ta, obs, trait_names, mode=mode)
            assert set(np.unique(res.joint_states)).issubset({0, 1}), (
                f"Non-binary JOINT states in {mode} mode"
            )

    def test_known_clade_marginals(self, fast_setup):
        """gA=[1,1,0,0]: Int1 (parent of T1,T2) should be mostly in state 1;
        Int2 (parent of T3,T4) should be mostly in state 0."""
        ta, obs, trait_names, _ = fast_setup
        res = fast_acr(ta, obs, trait_names, mode="ml")
        t_idx = trait_names.index("gA")
        mp = marginal_probs_df(res, t_idx)
        assert float(mp.loc["Int1", "1"]) > 0.5, "Int1 P(1) should be > 0.5 for gA"
        assert float(mp.loc["Int2", "1"]) < 0.5, "Int2 P(1) should be < 0.5 for gA"

    def test_empirical_pi1_equals_frequency(self, fast_setup):
        """Empirical π₁ must equal the observed leaf frequency for each trait."""
        ta, obs, trait_names, _ = fast_setup
        res = fast_acr(ta, obs, trait_names, mode="empirical")
        df = pd.DataFrame(_FAST_TRAITS, index=_FAST_TAXA)
        for t_idx, gene in enumerate(trait_names):
            expected_pi1 = float(df[gene].mean())
            assert res.pi1[t_idx] == pytest.approx(expected_pi1, abs=1e-6), (
                f"Empirical π₁ mismatch for {gene}"
            )

    def test_ml_log_lh_geq_empirical(self, fast_setup):
        """ML mode maximises the likelihood, so its log-LH must be ≥ empirical."""
        ta, obs, trait_names, _ = fast_setup
        res_emp = fast_acr(ta, obs, trait_names, mode="empirical")
        res_ml  = fast_acr(ta, obs, trait_names, mode="ml")
        assert np.all(res_ml.log_lh >= res_emp.log_lh - 1e-6), (
            "ML log-LH should be ≥ empirical log-LH for all traits"
        )

    def test_marginal_probs_df_has_correct_index(self, fast_setup):
        """marginal_probs_df index should match all node names in the tree."""
        ta, obs, trait_names, _ = fast_setup
        res = fast_acr(ta, obs, trait_names, mode="ml")
        mp = marginal_probs_df(res, 0)
        assert set(mp.index) == set(ta.node_names)
        assert "0" in mp.columns and "1" in mp.columns


# ===========================================================================
# reconstruct_chunk_fast and the command-line script
# ===========================================================================

@pytest.fixture(scope="module")
def chunk_setup(fast_tree):
    df  = pd.DataFrame(_FAST_TRAITS, index=_FAST_TAXA)
    ta  = build_tree_arrays(fast_tree)
    obs = build_obs_matrix(ta, df)
    ub  = compute_branch_upper_bound(fast_tree)
    gene_sums = {g: int(df[g].sum()) for g in _FAST_TRAITS}
    return ta, obs, list(_FAST_TRAITS.keys()), gene_sums, ub


class TestReconstructChunkFast:

    @pytest.mark.parametrize("mode", ["ml", "empirical"])
    def test_one_row_per_trait_with_output_columns(self, chunk_setup, mode):
        ta, obs, names, sums, ub = chunk_setup
        rows = reconstruct_chunk_fast(ta, obs, names, sums, ub, acr_mode=mode)
        assert [r["gene"] for r in rows] == names
        for row in rows:
            assert set(row) == set(OUTPUT_COLUMNS)

    def test_constant_trait_excluded(self, fast_tree):
        df = pd.DataFrame({"gConst": [0, 0, 0, 0], "gOk": [1, 1, 0, 0]}, index=_FAST_TAXA)
        ta  = build_tree_arrays(fast_tree)
        obs = build_obs_matrix(ta, df)
        rows = reconstruct_chunk_fast(ta, obs, ["gConst", "gOk"], {"gConst": 0, "gOk": 2},
                                      compute_branch_upper_bound(fast_tree))
        assert [r["gene"] for r in rows] == ["gOk"]

    def test_values_nonneg_finite(self, chunk_setup):
        ta, obs, names, sums, ub = chunk_setup
        for row in reconstruct_chunk_fast(ta, obs, names, sums, ub):
            for col in ("gains", "losses", "gains_flow", "losses_flow",
                        "gain_subsize_marginal", "loss_subsize_marginal"):
                assert row[col] >= 0 and np.isfinite(row[col]), col
            assert 0.0 <= row["root_prob"] <= 1.0


def test_script_writes_output_columns(tmp_path):
    """The script writes exactly OUTPUT_COLUMNS, one row per non-constant trait."""
    pd.DataFrame({**_FAST_TRAITS, "gConst": [1, 1, 1, 1]}, index=_FAST_TAXA).to_csv(
        tmp_path / "traits.csv")
    (tmp_path / "tree.nwk").write_text(_FAST_NEWICK + "\n")
    out = tmp_path / "acr.csv"
    r = subprocess.run(
        [sys.executable, str(_REPO / "simphyni" / "scripts" / "run_ancestral_reconstruction.py"),
         "--inputs_file", str(tmp_path / "traits.csv"), "--tree_file", str(tmp_path / "tree.nwk"),
         "--output_csv", str(out)],
        capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    df = pd.read_csv(out)
    assert list(df.columns) == OUTPUT_COLUMNS
    assert sorted(df.gene) == sorted(_FAST_TRAITS)
    assert dict(zip(df.gene, df["count"])) == {g: sum(v) for g, v in _FAST_TRAITS.items()}
