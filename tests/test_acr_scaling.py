"""
Tests for chunked processing in run_ancestral_reconstruction.py:

  Chunked processing with streaming CSV output
     - chunk_size < n_traits (multiple chunks)
     - chunk_size > n_traits (single chunk, same as original behaviour)
     - output correctness: same rows regardless of chunk size
"""

import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

import simphyni.scripts.run_ancestral_reconstruction as acr_mod

# ---------------------------------------------------------------------------
# Shared synthetic data
# ---------------------------------------------------------------------------

# A small 6-leaf tree with varied branch lengths
_NEWICK_6 = "((A:0.5,B:1.0)N1:0.5,(C:1.5,D:0.5)N2:1.0,(E:2.0,F:0.5)N3:0.5)Root;"

# 6 taxa, 8 traits — small enough for fast runs but has multiple chunks at chunk_size=3
_TRAIT_MATRIX = {
    "T1": [1, 1, 0, 0, 0, 0],  # cluster A/B
    "T2": [0, 0, 1, 1, 0, 0],  # cluster C/D
    "T3": [0, 0, 0, 0, 1, 1],  # cluster E/F
    "T4": [1, 0, 1, 0, 1, 0],  # every other
    "T5": [1, 1, 1, 0, 0, 0],  # first half
    "T6": [0, 0, 0, 1, 1, 1],  # second half
    "T7": [1, 0, 0, 0, 0, 1],  # tips A and F
    "T8": [0, 1, 1, 1, 1, 0],  # complement of T7
}
_TAXA = ["A", "B", "C", "D", "E", "F"]


@pytest.fixture(scope="module")
def trait_csv(tmp_path_factory) -> Path:
    p = tmp_path_factory.mktemp("data") / "traits.csv"
    df = pd.DataFrame(_TRAIT_MATRIX, index=_TAXA)
    df.index.name = "taxon"
    df.to_csv(p)
    return p


@pytest.fixture(scope="module")
def tree_nwk(tmp_path_factory) -> Path:
    p = tmp_path_factory.mktemp("data") / "tree.nwk"
    p.write_text(_NEWICK_6)
    return p


# ---------------------------------------------------------------------------
# Helper: run script via subprocess
# ---------------------------------------------------------------------------

_SCRIPT = str(Path(acr_mod.__file__).resolve())


def _run_acr(trait_csv, tree_nwk, out_csv, extra_args=()):
    """Run the ACR script in a subprocess."""
    cmd = [
        sys.executable, _SCRIPT,
        "--inputs_file", str(trait_csv),
        "--tree_file",   str(tree_nwk),
        "--output_csv",  str(out_csv),
        *extra_args,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    return result


# ===========================================================================
# Chunked streaming — output correctness
# ===========================================================================

class TestChunkedStreaming:

    def test_output_contains_all_traits(self, trait_csv, tree_nwk, tmp_path):
        """All 8 traits should appear in the output regardless of chunk size."""
        out = tmp_path / "out.csv"
        r = _run_acr(trait_csv, tree_nwk, out, ["--chunk-size", "3"])
        assert r.returncode == 0, f"Script failed:\n{r.stderr}"
        df = pd.read_csv(out)
        assert set(df["gene"]) == set(_TRAIT_MATRIX.keys())

    def test_output_has_expected_row_count(self, trait_csv, tree_nwk, tmp_path):
        out = tmp_path / "out.csv"
        r = _run_acr(trait_csv, tree_nwk, out, ["--chunk-size", "2"])
        assert r.returncode == 0, r.stderr
        df = pd.read_csv(out)
        assert len(df) == len(_TRAIT_MATRIX)

    def test_chunk_size_larger_than_traits_still_works(self, trait_csv, tree_nwk, tmp_path):
        """chunk_size > n_traits should produce a single chunk (original behaviour)."""
        out = tmp_path / "out.csv"
        r = _run_acr(trait_csv, tree_nwk, out, ["--chunk-size", "10000"])
        assert r.returncode == 0, r.stderr
        df = pd.read_csv(out)
        assert len(df) == len(_TRAIT_MATRIX)

    def test_small_chunk_equals_large_chunk_output(self, trait_csv, tree_nwk, tmp_path):
        """Chunked and single-chunk runs should produce identical numeric output."""
        out_small = tmp_path / "small_chunk.csv"
        out_large = tmp_path / "large_chunk.csv"

        r1 = _run_acr(trait_csv, tree_nwk, out_small, ["--chunk-size", "2"])
        r2 = _run_acr(trait_csv, tree_nwk, out_large, ["--chunk-size", "10000"])

        assert r1.returncode == 0, r1.stderr
        assert r2.returncode == 0, r2.stderr

        df1 = pd.read_csv(out_small).set_index("gene").sort_index()
        df2 = pd.read_csv(out_large).set_index("gene").sort_index()

        # Same columns
        assert set(df1.columns) == set(df2.columns), (
            f"Column mismatch:\n  small={sorted(df1.columns)}\n  large={sorted(df2.columns)}"
        )
        # Same numeric values for every trait
        shared_cols = [c for c in df1.columns if pd.api.types.is_numeric_dtype(df1[c])]
        pd.testing.assert_frame_equal(
            df1[shared_cols], df2[shared_cols], check_like=True, atol=1e-9
        )

    def test_no_duplicate_rows_across_chunks(self, trait_csv, tree_nwk, tmp_path):
        out = tmp_path / "out.csv"
        r = _run_acr(trait_csv, tree_nwk, out, ["--chunk-size", "3"])
        assert r.returncode == 0, r.stderr
        df = pd.read_csv(out)
        assert df["gene"].nunique() == len(df), "Duplicate gene rows found"

    def test_csv_header_written_exactly_once(self, trait_csv, tree_nwk, tmp_path):
        """Streaming appends must not repeat the header line."""
        out = tmp_path / "out.csv"
        r = _run_acr(trait_csv, tree_nwk, out, ["--chunk-size", "2"])
        assert r.returncode == 0, r.stderr
        text = out.read_text()
        header_line = text.splitlines()[0]
        # Header should not appear in any subsequent line
        data_lines = text.splitlines()[1:]
        assert not any(line == header_line for line in data_lines), (
            "Header row appears more than once in output CSV"
        )
