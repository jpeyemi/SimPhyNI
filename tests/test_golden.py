"""Golden-output regression test for the 3.0 default pipeline (see tests/golden/golden_lib.py).

Runs the real CLI on the S. epidermidis example in six variants and requires output identical to
the stored fixtures (floats to rtol 1e-9). Slow (~2 min); skip with `-m "not slow"`.

The fixtures are exact only for the library versions they were made with: newer numpy/scipy move the
smallest p-values by ~1e-5 relative. Set SIMPHYNI_GOLDEN_RTOL (CI uses 1e-4) to compare elsewhere.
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
                          rtol=float(os.environ.get("SIMPHYNI_GOLDEN_RTOL", "1e-9")))
    assert not errs, "\n".join(errs)
