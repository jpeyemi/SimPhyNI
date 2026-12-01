"""Golden-output regression fixtures for the 3.0 default pipeline.

Each variant runs the real CLI (`simphyni run`) on the S. epidermidis example with a fixed seed and
core count, and keeps the three result tables plus the ancestral-reconstruction columns that the
default pipeline reads. `make_golden.py` writes the fixtures; `tests/test_golden.py` re-runs every
variant and requires identical output (integers, booleans, strings and row order exactly; floats to
rtol 1e-9). Fixtures are tied to the numeric stack they were made with (numpy / scipy / numba),
so regenerate them after upgrading those.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
TREE = REPO / "example_inputs" / "Sepi_megatree.nwk"
TRAITS = REPO / "example_inputs" / "defense_systems_pivot.csv"
NA_TRAITS = HERE / "inputs" / "defense_systems_pivot_na.csv"
SAMPLE = "sepi"
CORES = "4"

# variant -> (traits file, extra CLI arguments)
VARIANTS = {
    "default": (TRAITS, []),
    "composite": (TRAITS, ["--composite"]),
    "run_traits": (TRAITS, ["-r", "0,1"]),
    "parquet": (TRAITS, ["--output-format", "parquet"]),
    "no_include_flagged": (TRAITS, ["--no-include-flagged"]),
    "na": (NA_TRAITS, []),
}
TABLES = ["simphyni_results", "simphyni_results_long", "simphyni_traits"]
# reconstruction columns read by the default pipeline (FLOW rates + calibration flags)
ACR_COLUMNS = ["gene", "gains", "losses", "count", "root_state", "gains_flow", "losses_flow",
               "gain_subsize_marginal", "loss_subsize_marginal", "dist_marginal",
               "loss_dist_marginal", "root_prob"]


def make_na_traits() -> None:
    """Deterministic copy of the example traits with ~3% of cells missing."""
    X = pd.read_csv(TRAITS, index_col=0)
    rng = np.random.default_rng(0)
    mask = rng.random(X.shape) < 0.03
    NA_TRAITS.parent.mkdir(parents=True, exist_ok=True)
    X.mask(mask).to_csv(NA_TRAITS)


def _read(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


def run_variant(name: str, workdir: Path) -> dict[str, pd.DataFrame]:
    traits, extra = VARIANTS[name]
    workdir.mkdir(parents=True, exist_ok=True)
    exe = Path(sys.executable).parent / "simphyni"
    env = dict(os.environ, PATH=f"{exe.parent}{os.pathsep}{os.environ.get('PATH', '')}")
    cmd = [str(exe), "run", "-T", str(traits), "-t", str(TREE), "-s", SAMPLE, "-o", "out",
           "--temp-dir", "tmp", "-c", CORES, "--seed", "1", *extra]
    p = subprocess.run(cmd, cwd=workdir, env=env, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"{name}: simphyni run failed\n{p.stdout[-3000:]}\n{p.stderr[-3000:]}")
    out = {}
    for t in TABLES:
        f = next((workdir / "out" / SAMPLE).glob(f"{t}.*"))
        out[t] = _read(f)
    acr = next(workdir.rglob("pastmlout*.csv"))
    a = pd.read_csv(acr)
    out["acr"] = a[[c for c in ACR_COLUMNS if c in a.columns]]
    return out


def save(name: str, tables: dict[str, pd.DataFrame]) -> None:
    d = HERE / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    for t, df in tables.items():
        df.to_parquet(d / f"{t}.parquet", index=False)


def load(name: str) -> dict[str, pd.DataFrame]:
    d = HERE / name
    return {p.stem: pd.read_parquet(p) for p in d.glob("*.parquet")}


def compare(expected: pd.DataFrame, got: pd.DataFrame, label: str, rtol: float = 1e-9,
            atol: float = 0.0) -> list[str]:
    errs = []
    if list(expected.columns) != list(got.columns):
        return [f"{label}: columns differ: {list(expected.columns)} vs {list(got.columns)}"]
    if len(expected) != len(got):
        return [f"{label}: {len(expected)} rows expected, got {len(got)}"]
    for c in expected.columns:
        e, g = expected[c].to_numpy(), got[c].to_numpy()
        if np.issubdtype(e.dtype, np.floating) and np.issubdtype(g.dtype, np.floating):
            if not np.allclose(e, g, rtol=rtol, atol=atol, equal_nan=True):
                i = int(np.nanargmax(np.abs(e - g)))
                errs.append(f"{label}.{c}: floats differ (row {i}: {e[i]!r} vs {g[i]!r})")
        else:
            if not pd.Series(e).equals(pd.Series(g)):
                i = int(np.flatnonzero(pd.Series(e).astype(str) != pd.Series(g).astype(str))[0])
                errs.append(f"{label}.{c}: values differ (row {i}: {e[i]!r} vs {g[i]!r})")
    return errs
