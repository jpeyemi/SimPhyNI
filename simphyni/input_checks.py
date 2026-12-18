"""Checks run by `simphyni run` before Snakemake starts.

Each problem found here would otherwise surface deep inside the pipeline as a traceback or as
"No traits were successfully reconstructed". Checks read only file headers, the index column
and the tree's tip names, so they stay cheap for large trait tables.
"""
from __future__ import annotations

import csv
import os
import sys
from collections import Counter

import pandas as pd

TRAIT_EXTENSIONS = (".csv", ".parquet")
MIN_TIPS = 4          # fewer shared tips cannot support a reconstruction or a 2x2 test
MIN_REPLICATES = 20   # below this the Monte-Carlo p-values and the tail fit are meaningless


class InputError(ValueError):
    """An input problem the user has to fix; the message says what and where."""


def _repeated(items) -> list[str]:
    return sorted(str(k) for k, n in Counter(items).items() if n > 1)


def parse_run_traits(val) -> list[int]:
    """`ALL` (or blank) -> []; otherwise a list of non-negative column indices."""
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return []
    s = str(val).strip()
    if s == "" or s.upper() == "ALL":
        return []
    try:
        idx = [int(x) for x in s.split(",")]
    except ValueError:
        raise InputError(
            f"--run-traits / run_traits must be ALL or comma-separated column indices "
            f"(0 = first trait column), got: {val!r}"
        ) from None
    if any(i < 0 for i in idx):
        raise InputError(f"--run-traits indices must be >= 0, got: {val!r}")
    if len(set(idx)) != len(idx):
        raise InputError(f"--run-traits lists a column more than once: {val!r}")
    return idx


def _trait_header(path: str) -> tuple[list[str], list[str]]:
    """(raw header names of the trait columns, row names) without loading trait data."""
    if path.lower().endswith(".parquet"):
        import pyarrow.parquet as pq
        from simphyni.scripts.traits_io import get_trait_metadata
        index_col, traits = get_trait_metadata(path)
        rows = pq.read_table(path, columns=[index_col]).column(index_col).to_pylist()
        return list(traits), [str(r) for r in rows]
    with open(path, newline="") as fh:
        header = next(csv.reader(fh), [])
    rows = pd.read_csv(path, usecols=[0], dtype=str, keep_default_na=False).iloc[:, 0]
    return header[1:], rows.tolist()


def _tree_tips(path: str):
    from ete3 import Tree
    try:
        tree = Tree(path)
    except Exception:
        try:
            tree = Tree(path, format=1)
        except Exception as e:
            raise InputError(f"Could not read the tree {path} as Newick: {e}") from None
    return tree


def check_sample(name: str, traits: str, tree: str, run_traits, min_prev, max_prev) -> list[str]:
    """Validate one sample. Raises InputError; returns warnings (strings) for softer problems."""
    notes: list[str] = []
    where = f"sample '{name}'"
    for label, path in (("trait table", traits), ("tree", tree)):
        if not os.path.isfile(path):
            raise InputError(f"{where}: {label} not found: {path}")
    if not traits.lower().endswith(TRAIT_EXTENSIONS):
        raise InputError(
            f"{where}: the trait table must be .csv (comma-separated) or .parquet, got "
            f"{os.path.basename(traits)}. Convert it first, e.g. "
            f"pd.read_csv(path, sep='\\t').to_csv('traits.csv', index=False)"
        )
    try:
        min_prev, max_prev = float(min_prev), float(max_prev)
    except (TypeError, ValueError):
        raise InputError(f"{where}: MinPrev/MaxPrev must be numbers, got {min_prev!r}, {max_prev!r}") from None
    if not (0.0 <= min_prev <= max_prev <= 1.0):
        raise InputError(
            f"{where}: need 0 <= min-prev <= max-prev <= 1, got min-prev={min_prev}, max-prev={max_prev}"
        )

    trait_names, rows = _trait_header(traits)
    if len(trait_names) < 2:
        raise InputError(f"{where}: the trait table needs at least 2 trait columns (first column = tip names)")
    dup_traits = _repeated(trait_names)
    if dup_traits:
        raise InputError(f"{where}: repeated trait column name(s): {', '.join(dup_traits[:10])}")
    empty = [i for i, t in enumerate(trait_names) if not str(t).strip()]
    if empty:
        raise InputError(f"{where}: trait column(s) at position {empty[:10]} have no name")
    dup_rows = _repeated(rows)
    if dup_rows:
        raise InputError(
            f"{where}: repeated tip name(s) in the trait table's first column: {', '.join(dup_rows[:10])}. "
            f"The first column must hold one unique tip name per row."
        )

    idx = parse_run_traits(run_traits)
    bad = [i for i in idx if i >= len(trait_names)]
    if bad:
        raise InputError(
            f"{where}: --run-traits index {bad} is out of range; the table has {len(trait_names)} "
            f"trait columns (valid indices 0-{len(trait_names) - 1})"
        )

    t = _tree_tips(tree)
    tips = t.get_leaf_names()
    dup_tips = _repeated(tips)
    if dup_tips:
        raise InputError(f"{where}: repeated tip name(s) in the tree: {', '.join(dup_tips[:10])}")
    shared = set(tips) & set(rows)
    if len(shared) < MIN_TIPS:
        raise InputError(
            f"{where}: only {len(shared)} tree tip(s) match the trait table's row names "
            f"(tree tips e.g. {tips[:3]}; table rows e.g. {rows[:3]}). The first column of the "
            f"trait table must hold the tip names exactly."
        )
    if len(shared) < len(tips) or len(shared) < len(rows):
        notes.append(
            f"{where}: {len(shared)} tips are in both the tree and the trait table "
            f"({len(tips) - len(shared)} tree tips and {len(rows) - len(shared)} table rows are "
            f"unmatched and will be dropped)"
        )
    if len(t.get_children()) > 2:
        notes.append(
            f"{where}: the tree's root has {len(t.get_children())} children, so the tree looks "
            f"unrooted. SimPhyNI expects a rooted tree (outgroup or midpoint rooting)."
        )
    lengths = {round(n.dist, 12) for n in t.iter_descendants()}
    if lengths <= {0.0, 1.0}:
        notes.append(
            f"{where}: the tree has no informative branch lengths (all are 0 or 1). Gain/loss rates "
            f"need branch lengths; use a tree with lengths."
        )
    return notes


def check_options(args) -> None:
    """Validate run-wide options (raises InputError)."""
    trials = getattr(args, "trials", 512)
    refine_n = getattr(args, "refine_n", 32768)
    refine_p = getattr(args, "refine_p", 0.01)
    refine_max_pairs = getattr(args, "refine_max_pairs", 5000)
    cores = getattr(args, "cores", None)
    if trials < MIN_REPLICATES:
        raise InputError(f"--trials must be at least {MIN_REPLICATES}, got {trials}")
    if refine_n < MIN_REPLICATES:
        raise InputError(f"--refine-n must be at least {MIN_REPLICATES}, got {refine_n}")
    if not (0.0 <= refine_p <= 1.0):
        raise InputError(f"--refine-p must be between 0 and 1 (0 disables), got {refine_p}")
    if refine_max_pairs < 0:
        raise InputError(f"--refine-max-pairs must be >= 0, got {refine_max_pairs}")
    if cores is not None and cores < 1:
        raise InputError(f"--cores must be >= 1 (omit it to use all cores), got {cores}")


def check_samples(samples: pd.DataFrame) -> None:
    """Validate every sample; print soft warnings. Raises InputError on the first hard problem."""
    for _, r in samples.iterrows():
        for note in check_sample(str(r["Sample"]), str(r["Traits"]), str(r["Tree"]),
                                 r.get("run_traits"), r.get("MinPrev"), r.get("MaxPrev")):
            print(f"Warning: {note}", file=sys.stderr)
