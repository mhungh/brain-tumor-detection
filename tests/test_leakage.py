"""Tests verifying zero MD5/dHash data leakage across Train/Val/Test splits."""

from pathlib import Path
import pandas as pd


MANIFEST = Path(__file__).resolve().parents[1] / "artifacts" / "clean_manifest.csv"


def test_manifest_exists_and_clean():
    assert MANIFEST.exists(), f"Missing manifest at {MANIFEST}"
    df = pd.read_csv(MANIFEST)
    assert len(df) > 1000
    assert set(df["split"].unique()) == {"train", "val", "test"}
    assert set(df["label_binary"].unique()) == {0, 1}


def test_zero_cross_split_leakage():
    df = pd.read_csv(MANIFEST)
    splits = {s: df[df["split"] == s] for s in ("train", "val", "test")}

    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        md5_a, md5_b = set(splits[a]["md5"]), set(splits[b]["md5"])
        dh_a, dh_b = set(splits[a]["dhash_hex"]), set(splits[b]["dhash_hex"])
        assert len(md5_a & md5_b) == 0, f"MD5 leakage between {a} and {b}"
        assert len(dh_a & dh_b) == 0, f"dHash leakage between {a} and {b}"
