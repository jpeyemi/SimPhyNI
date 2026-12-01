"""Write the golden-output fixtures (see golden_lib.py). Run from the repo root:

    python tests/golden/make_golden.py
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import golden_lib as G  # noqa: E402

if __name__ == "__main__":
    G.make_na_traits()
    for name in G.VARIANTS:
        with tempfile.TemporaryDirectory() as d:
            G.save(name, G.run_variant(name, Path(d)))
        print("wrote", name)
