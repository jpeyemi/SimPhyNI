"""End-to-end checks that reruns into an existing output directory use the current inputs and
options (fixed in 3.0.1). Slow: runs the real CLI; skip with `-m "not slow"`."""
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
TREE = REPO / "example_inputs" / "Sepi_megatree.nwk"
TRAITS = REPO / "example_inputs" / "defense_systems_pivot.csv"
EXE = Path(sys.executable).parent / "simphyni"
ENV = dict(os.environ, PATH=f"{EXE.parent}{os.pathsep}{os.environ.get('PATH', '')}")


def _run(cwd, *args):
    p = subprocess.run([str(EXE), "run", *args], cwd=cwd, env=ENV, capture_output=True, text=True)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    return p.stdout + p.stderr


@pytest.fixture
def traits(tmp_path):
    df = pd.read_csv(TRAITS, index_col=0)
    prev = (df > 0.5).mean()
    df = df.loc[:, (prev > 0.1) & (prev < 0.9)]          # traits that pass the default filter
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    df.iloc[:, :8].to_csv(a)
    df.iloc[:, :5].to_csv(b)
    return a, b


@pytest.mark.slow
def test_reruns_pick_up_new_inputs_and_changed_options(tmp_path, traits):
    a, b = traits
    common = ["-t", str(TREE), "-s", "s", "-o", "out", "-c", "2", "--seed", "1"]
    _run(tmp_path, "-T", str(a), *common)
    n = lambda: len(pd.read_csv(tmp_path / "out" / "s" / "simphyni_traits.csv"))
    assert n() == 8

    # a different trait table under the same sample name replaces the old one
    _run(tmp_path, "-T", str(b), *common)
    assert n() == 5

    # an identical rerun is cached
    assert "Nothing to be done" in _run(tmp_path, "-T", str(b), *common)

    # an option that is not part of the shell template text still triggers a rerun
    log = _run(tmp_path, "-T", str(b), *common, "--plot")
    assert "Nothing to be done" not in log
    assert list((tmp_path / "out" / "s").glob("*.png"))


@pytest.mark.slow
def test_zero_values_and_batch_defaults_reach_the_pipeline(tmp_path, traits):
    a, _ = traits
    log = _run(tmp_path, "-T", str(a), "-t", str(TREE), "-o", "o1", "--refine-p", "0",
               "--seed", "0", "--dry-run")
    assert "--refine-p 0.0" in log and "--seed 0" in log

    # batch file with relative paths and no MinPrev/MaxPrev/run_traits columns
    d = tmp_path / "batch" / "data"
    d.mkdir(parents=True)
    (d / "t.csv").write_text(a.read_text())
    (d / "tree.nwk").write_text(TREE.read_text())
    (tmp_path / "batch" / "samples.csv").write_text("Sample,Tree,Traits\nb1,data/tree.nwk,data/t.csv\n")
    log = _run(tmp_path, "-S", "batch/samples.csv", "-o", "o2", "--min-prev", "0.3",
               "--max-prev", "0.5", "-r", "0", "--dry-run")
    assert '0.3 0.5 "0"' in log
