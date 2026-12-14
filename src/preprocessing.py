# preprocessing.py
# Rebuilds the cleaned women's dataset from the raw MICS 2019 files.

import pandas as pd
import numpy as np
import pyreadstat


def build_target(wm):
    """Target: 1 = used internet in last 3 months, 0 = did not, NaN = unknown."""
    target = pd.Series(np.nan, index=wm.index)

    # MT10 was answered, so use it directly
    target[wm["MT10"].isin([1, 2, 3])] = 1
    target[wm["MT10"] == 0] = 0

    # MT10 is blank because she said she never used the internet (MT9 = 2)
    target[(wm["MT9"] == 2) & (wm["MT10"].isnull())] = 0

    return target


def add_labels(df, meta, columns):
    """Add a readable text column (like welevel_label) for each coded column."""
    for col in columns:
        df[col + "_label"] = df[col].map(meta.variable_value_labels[col])
    return df


def build_literacy(df):
    """Literacy from WB14. Women with secondary+ were not tested, so we count them as literate."""
    literacy = pd.Series(np.nan, index=df.index, dtype="object")

    literacy[df["welevel_label"].isin(["Secondary", "Higher secondary+"])] = "Secondary or higher"
    literacy[df["WB14"] == 1] = "Cannot read"
    literacy[df["WB14"] == 2] = "Reads part of sentence"
    literacy[df["WB14"] == 3] = "Reads whole sentence"

    return literacy


def build_dataset(raw_folder="../data/raw"):
    # load the raw files
    wm, meta = pyreadstat.read_sav(raw_folder + "/wm.sav")
    hh, hh_meta = pyreadstat.read_sav(raw_folder + "/hh.sav")

    # keep completed interviews only
    print("WM17 codes:")
    print(wm["WM17"].value_counts(dropna=False))
    wm = wm[wm["WM17"] == 1].copy()
    print("Completed interviews:", len(wm))

    # target
    wm["target"] = build_target(wm)

    # pick columns (HH1 is the cluster/PSU)
    keep = ["HH1", "HH2", "LN", "wmweight", "stratum", "target",
            "WAGE", "welevel", "windex5", "HH6", "HH7", "MT11", "WB14"]
    df = wm[keep].copy()

    # drop women whose target is unknown
    print("Unknown target dropped:", df["target"].isnull().sum())
    df = df.dropna(subset=["target"])

    # 9 means NO RESPONSE, so make it missing
    df.loc[df["MT11"] == 9, "MT11"] = np.nan

    # readable labels
    df = add_labels(df, meta, ["WAGE", "welevel", "windex5", "HH6", "HH7", "MT11"])
    df["HH7_label"] = df["HH7_label"].replace("Mymenshing", "Mymensingh")
    df["MT11_label"] = df["MT11_label"].replace("NO RESPONSE", np.nan)

    # literacy
    df["literacy"] = build_literacy(df)

    # household internet access (many women : one household)
    rows_before = len(df)
    hh_small = hh[["HH1", "HH2", "HC13"]].copy()
    df = df.merge(hh_small, on=["HH1", "HH2"], how="left", validate="m:1")
    assert len(df) == rows_before, "merge changed the number of women"

    df.loc[df["HC13"] == 9, "HC13"] = np.nan
    df["HC13_label"] = df["HC13"].map({1.0: "YES", 2.0: "NO"})

    # final checks
    assert df["target"].isin([0, 1]).all()
    assert df.duplicated(subset=["HH1", "HH2", "LN"]).sum() == 0

    return df


if __name__ == "__main__":
    df = build_dataset()
    df.to_csv("../data/processed/women_clean.csv", index=False)
    print("Saved:", df.shape)