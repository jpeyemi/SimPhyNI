#!/usr/bin/env python
"""
run_ancestral_reconstruction.py
================================
Ancestral state reconstruction and gain/loss statistics for every trait, with the fast Numba F81
engine (fast_binary_acr, ~6 ms per trait in ML mode). Both the joint (MAP) and the marginal
reconstruction are computed, and one CSV row is written per trait with the columns the SimPhyNI
pipeline reads:

  gene, count                     trait name and number of tips with the trait
  gains, losses, root_state       discrete counts from the joint reconstruction (used to flag traits
                                  whose null is poorly calibrated)
  gains_flow, losses_flow         Σ max(0, P(child=1) − P(parent=1)) and the reverse over branches
  gain_subsize_marginal           Σ P(parent=0) × branch length (lengths capped at the IQR bound)
  loss_subsize_marginal           Σ P(parent=1) × branch length (same cap)
  dist_marginal, loss_dist_marginal  depth of the first node with P(1) ≥ 0.5 / < 0.5
  root_prob                       P(root = 1)

runSimPhyNI.py turns these into simulation rates (FLOW counting; Simulation/simulation.py,
build_sim_params). Traits are processed in chunks (--chunk-size) with streaming CSV output, so
peak memory is proportional to the chunk, not the total number of traits.

Options
-------
--acr_mode ml          jointly optimise the rate scale and π₁ (default)
--acr_mode empirical   fix π₁ to the observed tip frequency (~12× faster, slightly less accurate)
--prefilter            Fisher-test pre-filter before reconstruction (off by default)
-r N                   N query traits for one-vs-rest mode (used by the pre-filter)
"""

import argparse
import gc
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from ete3 import Tree

warnings.filterwarnings("ignore")

# Ensure the scripts directory is on sys.path so sibling modules import both when run as a
# script (Snakemake) and when imported as a package module.
sys.path.insert(0, str(Path(__file__).parent))
from fast_binary_acr import build_obs_matrix, build_tree_arrays, fast_acr  # noqa: E402
from traits_io import (  # noqa: E402
    compute_gene_sums,
    get_trait_metadata,
    load_trait_columns,
    prefilter_traits_chunked,
)

OUTPUT_COLUMNS = [
    "gene", "gains", "losses", "count", "root_state",
    "gains_flow", "losses_flow",
    "gain_subsize_marginal", "loss_subsize_marginal",
    "dist_marginal", "loss_dist_marginal", "root_prob",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def label_internal_nodes(tree: Tree) -> Tree:
    """Assign unique names to any unnamed internal nodes (in-place)."""
    counter = 0
    for node in tree.traverse():
        if not node.is_leaf() and not node.name:
            node.name = f"N{counter}"
            counter += 1
    return tree


def compute_branch_upper_bound(tree: Tree) -> float:
    """Upper branch-length bound for the subsize denominators: Q3 + 0.5 IQR in log10 space."""
    bls = np.array([n.dist for n in tree.traverse() if not n.is_root() and n.dist > 0])
    if len(bls) == 0:
        return float("inf")
    log_bl = np.log10(bls)
    q1, q3 = np.percentile(log_bl, [25, 75])
    iqr = q3 - q1
    return 10 ** (q3 + 0.5 * iqr)


# ---------------------------------------------------------------------------
# Reconstruction and statistics
# ---------------------------------------------------------------------------

def reconstruct_chunk_fast(ta, obs_chunk: np.ndarray, trait_names: list, gene_sums_map: dict,
                           upper_bound: float, acr_mode: str = "ml") -> list:
    """Run fast_acr() on a chunk of traits and return one statistics dict per trait.

    Constant traits (fewer than two distinct known tip states) are skipped.

    ta            : TreeArrays from build_tree_arrays()
    obs_chunk     : int8[n_traits, n_nodes] from build_obs_matrix()
    trait_names   : names of the obs_chunk rows
    gene_sums_map : {gene: number of tips with the trait} for the 'count' column
    upper_bound   : IQR-derived branch-length cap for the subsize denominators
    acr_mode      : 'ml' or 'empirical'
    """
    valid_idx = []
    for t_idx in range(len(trait_names)):
        leaf_vals = obs_chunk[t_idx, ta.leaf_node_idx]
        known = leaf_vals[leaf_vals >= 0]
        if len(known) >= 2 and not (known == known[0]).all():
            valid_idx.append(t_idx)
    if not valid_idx:
        return []
    valid_names = [trait_names[i] for i in valid_idx]
    result = fast_acr(ta, obs_chunk[valid_idx, :], valid_names, mode=acr_mode)
    return _vectorized_stats(ta, result, valid_names, gene_sums_map, upper_bound)


def _vectorized_stats(ta, result, names, gene_sums_map, upper_bound):
    """Gain/loss statistics for every trait at once from fast_acr output (see module docstring)."""
    n_tr = len(names)
    nonroot = ta.parent >= 0
    par = ta.parent[nonroot]
    bl = ta.bl[nonroot]
    nd = ta.nd[nonroot]
    out = {"gene": list(names),
           "count": [int(gene_sums_map.get(g, 0)) for g in names]}
    inf = np.inf

    # joint reconstruction: discrete gains/losses and root state
    S = result.joint_states.astype(np.int8)                         # traits x nodes
    sc = S[:, nonroot]                                              # child state per edge
    c1, c0 = sc == 1, sc == 0
    # gains: internal nodes in state 0 with at least one child in state 1 (losses likewise)
    has1 = np.zeros((n_tr, ta.n_nodes), bool)
    has0 = np.zeros((n_tr, ta.n_nodes), bool)
    np.logical_or.at(has1.T, par, c1.T)
    np.logical_or.at(has0.T, par, c0.T)
    out["gains"] = ((S == 0) & has1).sum(axis=1).astype(float)
    out["losses"] = ((S == 1) & has0).sum(axis=1).astype(float)
    out["root_state"] = S[:, ta.root_idx].astype(int)

    # marginal reconstruction: FLOW rates, subsize denominators, emergence depths, root
    P = result.marginal_p1
    pc, pp = P[:, nonroot], P[:, par]
    q0 = 1.0 - pp
    eff = np.minimum(bl, upper_bound)
    out["gains_flow"] = np.maximum(0.0, pc - pp).sum(1)
    out["losses_flow"] = np.maximum(0.0, pp - pc).sum(1)
    out["gain_subsize_marginal"] = (q0 * eff).sum(1)
    out["loss_subsize_marginal"] = (pp * eff).sum(1)
    out["dist_marginal"] = np.where(pc >= 0.5, nd, inf).min(1)
    out["loss_dist_marginal"] = np.where(pc < 0.5, nd, inf).min(1)
    out["root_prob"] = P[:, ta.root_idx]
    return pd.DataFrame(out).to_dict("records")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Ancestral state reconstruction + gain/loss statistics "
                    "(fast Numba F81 engine, ~6 ms/trait).")
    parser.add_argument("--inputs_file", required=True,
                        help="Reformatted trait table (CSV or Parquet; rows=taxa, cols=traits)")
    parser.add_argument("--tree_file", required=True, help="Reformatted Newick tree file")
    parser.add_argument("--output_csv", required=True, help="Output CSV path (pastmlout.csv)")
    parser.add_argument("--chunk-size", type=int, default=10_000, dest="chunk_size",
                        help="Number of traits processed per memory chunk "
                             "(lower = less peak RAM; default: 10000)")
    parser.add_argument(
        "--acr_mode", choices=["empirical", "ml"], default="ml",
        help="'ml' (default) jointly optimises the rate scale and π₁; 'empirical' fixes π₁ to "
             "the observed tip frequency (faster, slightly less accurate for frequent genes).")
    parser.add_argument("--prefilter", action=argparse.BooleanOptionalAction, default=False,
                        help="Pre-filter traits by Fisher exact test before reconstruction")
    parser.add_argument("-r", "--run_traits", type=int, default=0,
                        help="Number of 'query' traits for one-vs-rest mode (0 = all-vs-all)")
    args = parser.parse_args()

    inputs_file = args.inputs_file
    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    # ---- Load tree once; compute shared upper bound ----
    master_tree = Tree(args.tree_file, format=1)
    leaves_in_tree = set(master_tree.get_leaf_names())

    # ---- Resolve trait list and taxa without loading the full matrix ----
    index_col, all_traits = get_trait_metadata(inputs_file)
    obs_index_df = load_trait_columns(inputs_file, [], index_col)
    valid_index: set[str] = set(obs_index_df.index) & leaves_in_tree
    if len(valid_index) < 2:
        print(f"ERROR: only {len(valid_index)} tree tip(s) match the trait table's row names.",
              file=sys.stderr, flush=True)
        sys.exit(1)

    # Tree tips without trait data are pruned, exactly as the simulation does
    # (TreeSimulator._collapse_tree_tips), so the rates are estimated on the same tree that is
    # simulated. Keeping them as unknown tips biased the gain/loss rates downwards.
    if len(valid_index) < len(leaves_in_tree):
        print(f"Pruning {len(leaves_in_tree) - len(valid_index)} tree tip(s) that are not in the "
              f"trait table ({len(valid_index)} tips kept).", flush=True)
        master_tree.prune([n for n in master_tree.get_leaf_names() if n in valid_index],
                          preserve_branch_length=True)
    label_internal_nodes(master_tree)
    upper_bound = compute_branch_upper_bound(master_tree)

    # ---- Optional pre-filter (chunked Fisher test; never loads the full matrix) ----
    if args.prefilter:
        print("Pre-filtering traits by Fisher exact test (chunked) ...", flush=True)
        sample_ids_unfiltered = prefilter_traits_chunked(
            inputs_file, index_col, valid_rows=valid_index, run_traits=args.run_traits)
        print(f"  {len(sample_ids_unfiltered)} traits retained (of {len(all_traits)} input)",
              flush=True)
    else:
        sample_ids_unfiltered = all_traits

    # ---- Per-column sums, streamed in batches ----
    print("Computing trait counts ...", flush=True)
    gene_sums = compute_gene_sums(inputs_file, index_col, valid_index)
    sample_ids = [g for g in sample_ids_unfiltered if g in gene_sums]
    print(f"Running reconstruction for {len(sample_ids)} traits "
          f"(engine=fast_acr[{args.acr_mode}]) ...", flush=True)

    # ---- One-time setup: clamp zero-length branches, build arrays, JIT warm-up ----
    for _n in master_tree.traverse():
        if not _n.is_root() and _n.dist <= 0:
            _n.dist = 1e-8
    ta = build_tree_arrays(master_tree)
    _d = np.zeros((1, ta.n_nodes), dtype=np.int8)
    if len(ta.leaf_node_idx) >= 2:
        _d[0, ta.leaf_node_idx[0]] = 0
        _d[0, ta.leaf_node_idx[1]] = 1
    fast_acr(ta, _d, ["_warmup_"], mode=args.acr_mode)
    print("  Numba JIT warm-up complete.", flush=True)

    # ---- Chunked reconstruction with streaming CSV output ----
    total = len(sample_ids)
    success = 0
    first_chunk = True
    for chunk_start in range(0, total, args.chunk_size):
        chunk_ids = sample_ids[chunk_start: chunk_start + args.chunk_size]
        obs_chunk_df = load_trait_columns(inputs_file, chunk_ids, index_col)
        obs_chunk_df = obs_chunk_df.loc[obs_chunk_df.index.isin(valid_index)]
        obs_matrix = build_obs_matrix(ta, obs_chunk_df)
        rows = reconstruct_chunk_fast(ta, obs_matrix, chunk_ids, gene_sums, upper_bound,
                                      args.acr_mode)
        if rows:
            df_chunk = pd.DataFrame(rows)[OUTPUT_COLUMNS]
            df_chunk.to_csv(output_csv, index=False, mode="w" if first_chunk else "a",
                            header=first_chunk)
            success += len(rows)
            first_chunk = False
        chunk_end = min(chunk_start + args.chunk_size, total)
        print(f"  [{chunk_end}/{total}] chunk written ({len(rows)}/{len(chunk_ids)} succeeded)",
              flush=True)
        del rows, obs_chunk_df, obs_matrix
        gc.collect()

    if first_chunk:
        print("ERROR: No traits were successfully reconstructed.", file=sys.stderr, flush=True)
        sys.exit(1)

    print(f"\n[OK] Results written -> {output_csv}", flush=True)
    print("\n".join([
        f"Output CSV: {output_csv}",
        f"Total traits attempted : {len(sample_ids)}",
        f"Successful             : {success}",
        f"Failed                 : {len(sample_ids) - success}",
        f"Engine                 : fast_acr[{args.acr_mode}]",
        "\nJob complete.",
    ]))


if __name__ == "__main__":
    main()
