"""Pre-run input checks (simphyni/input_checks.py), on real files."""
import argparse

import pandas as pd
import pytest

from simphyni.input_checks import InputError, check_options, check_sample, parse_run_traits

TREE = "((A:1,B:1):1,(C:1,(D:1,E:1):0.5):1);"


@pytest.fixture
def files(tmp_path):
    def make(traits=None, tree=TREE, name="traits.csv"):
        if traits is None:
            traits = pd.DataFrame({"g1": [1, 0, 1, 0, 1], "g2": [0, 1, 1, 0, 0]},
                                  index=list("ABCDE"))
        tp = tmp_path / name
        if name.endswith(".parquet"):
            traits.to_parquet(tp)
        else:
            traits.to_csv(tp)
        nw = tmp_path / "tree.nwk"
        nw.write_text(tree)
        return str(tp), str(nw)
    return make


def test_valid_inputs_pass_without_warnings(files):
    t, nw = files()
    assert check_sample("s", t, nw, "ALL", 0.05, 0.95) == []


def test_parquet_input_is_checked(files):
    df = pd.DataFrame({"g1": [1, 0, 1, 0, 1], "g2": [0, 1, 1, 0, 0]}, index=list("ABCDE"))
    t, nw = files(df, name="traits.parquet")
    assert check_sample("s", t, nw, "0", 0.05, 0.95) == []


@pytest.mark.parametrize("val, expected", [
    ("ALL", []), ("all", []), ("", []), (None, []), (float("nan"), []), ("0,3", [0, 3]), (2, [2]),
])
def test_parse_run_traits(val, expected):
    assert parse_run_traits(val) == expected


@pytest.mark.parametrize("val", ["Abi2", "-1", "0,0", "1;2"])
def test_parse_run_traits_rejects(val):
    with pytest.raises(InputError):
        parse_run_traits(val)


def test_tsv_is_rejected_with_a_hint(files, tmp_path):
    t, nw = files()
    tsv = tmp_path / "traits.tsv"
    tsv.write_text(open(t).read().replace(",", "\t"))
    with pytest.raises(InputError, match=r"\.csv .*or \.parquet"):
        check_sample("s", str(tsv), nw, "ALL", 0.05, 0.95)


def test_missing_file(files):
    _, nw = files()
    with pytest.raises(InputError, match="not found"):
        check_sample("s", "does_not_exist.csv", nw, "ALL", 0.05, 0.95)


def test_prevalence_bounds(files):
    t, nw = files()
    with pytest.raises(InputError, match="min-prev <= max-prev"):
        check_sample("s", t, nw, "ALL", 0.9, 0.1)


def test_run_traits_out_of_range(files):
    t, nw = files()
    with pytest.raises(InputError, match="out of range"):
        check_sample("s", t, nw, "5", 0.05, 0.95)


def test_repeated_tip_names_in_table(files):
    df = pd.DataFrame({"g1": [1, 0, 1, 0, 1], "g2": [0, 1, 1, 0, 0]}, index=list("ABCDD"))
    t, nw = files(df)
    with pytest.raises(InputError, match="repeated tip name"):
        check_sample("s", t, nw, "ALL", 0.05, 0.95)


def test_repeated_trait_names(files, tmp_path):
    p = tmp_path / "dup.csv"
    p.write_text("id,g1,g1\nA,1,0\nB,0,1\nC,1,1\nD,0,0\nE,1,0\n")
    _, nw = files()
    with pytest.raises(InputError, match="repeated trait column"):
        check_sample("s", str(p), nw, "ALL", 0.05, 0.95)


def test_single_trait_is_rejected(files):
    t, nw = files(pd.DataFrame({"g1": [1, 0, 1, 0, 1]}, index=list("ABCDE")))
    with pytest.raises(InputError, match="at least 2 trait"):
        check_sample("s", t, nw, "ALL", 0.05, 0.95)


def test_no_tip_overlap(files):
    df = pd.DataFrame({"g1": [1, 0, 1, 0, 1], "g2": [0, 1, 1, 0, 0]}, index=list("VWXYZ"))
    t, nw = files(df)
    with pytest.raises(InputError, match="match the trait table"):
        check_sample("s", t, nw, "ALL", 0.05, 0.95)


def test_partial_overlap_unrooted_and_lengthless_trees_warn(files):
    df = pd.DataFrame({"g1": [1, 0, 1, 0, 1, 1], "g2": [0, 1, 1, 0, 0, 1]}, index=list("ABCDEZ"))
    t, nw = files(df, tree="(A,B,(C,(D,E)));")
    notes = " ".join(check_sample("s", t, nw, "ALL", 0.05, 0.95))
    assert "5 tips are in both" in notes
    assert "looks unrooted" in notes
    assert "no informative branch lengths" in notes


@pytest.mark.parametrize("opt, val", [("trials", 10), ("refine_n", 5), ("refine_p", 1.5),
                                      ("refine_max_pairs", -1), ("cores", 0)])
def test_option_bounds(opt, val):
    args = argparse.Namespace(trials=512, refine_n=32768, refine_p=0.01, refine_max_pairs=5000,
                              cores=None)
    setattr(args, opt, val)
    with pytest.raises(InputError):
        check_options(args)
