"""Golden-output regression test for the 3.0 default pipeline (see tests/golden/golden_lib.py).

Runs the real CLI on the S. epidermidis example in six variants and requires output identical to
the stored fixtures (floats to rtol 1e-9). Slow (~2 min); skip with `-m "not slow"`.

The fixtures are exact only for the platform and library versions they were made with. Elsewhere
(other numpy/scipy versions, or another BLAS for the float32 weighted sums) the smallest p-values move
by ~1e-5 relative and near-zero effects by ~1e-7 absolute, with identical calls. Set
SIMPHYNI_GOLDEN_RTOL and SIMPHYNI_GOLDEN_ATOL to compare there (CI uses 1e-4 and 1e-6).
"""
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "golden"))
import golden_lib as G  # noqa: E402


@pytest.mark.slow
@pytest.mark.parametrize("variant", list(G.VARIANTS))
def test_golden_output(variant, tmp_path):
    expected = G.load(variant)
    assert expected, f"no fixtures for {variant}; run tests/golden/make_golden.py"
    got = G.run_variant(variant, tmp_path)
    errs = []
    for name, df in expected.items():
        errs += G.compare(df, got[name], f"{variant}/{name}",
                          rtol=float(os.environ.get("SIMPHYNI_GOLDEN_RTOL", "1e-9")),
                          atol=float(os.environ.get("SIMPHYNI_GOLDEN_ATOL", "0")))
    assert not errs, "\n".join(errs)
