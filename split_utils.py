# -*- coding: utf-8 -*-

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split


def _has_both_labels(df: pd.DataFrame) -> bool:
    return df["label"].nunique() >= 2


def _safe_group_split(
    df: pd.DataFrame,
    test_size: float,
    seed: int,
    max_tries: int = 30,
):
    """
    Group-aware split by clean_text with retry to keep both labels in each side.
    """
    if "clean_text" not in df.columns:
        raise ValueError("group split requires clean_text column")

    for offset in range(max_tries):
        rs = seed + offset
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=rs)
        left_idx, right_idx = next(gss.split(df, groups=df["clean_text"]))
        left_df = df.iloc[left_idx].copy()
        right_df = df.iloc[right_idx].copy()
        if _has_both_labels(left_df) and _has_both_labels(right_df):
            return left_df, right_df

    raise ValueError(
        f"Could not build group split with both labels after {max_tries} tries."
    )


def split_dataset(
    df: pd.DataFrame,
    seed: int = 42,
    mode: str = "stratified",
):
    """
    Split dataset into train/val/test with 70/10/20 ratio.

    mode:
      - stratified: standard random stratified split by label
      - group: no clean_text overlap across train/val/test
    """
    if mode not in {"stratified", "group"}:
        raise ValueError("mode must be one of: stratified, group")

    if mode == "stratified":
        trainval_df, test_df = train_test_split(
            df, test_size=0.20, random_state=seed, stratify=df["label"]
        )
        train_df, val_df = train_test_split(
            trainval_df,
            test_size=0.125,
            random_state=seed,
            stratify=trainval_df["label"],
        )
    else:
        trainval_df, test_df = _safe_group_split(df, test_size=0.20, seed=seed)
        train_df, val_df = _safe_group_split(
            trainval_df, test_size=0.125, seed=seed + 1000
        )

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def split_summary(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame):
    rows = []
    for name, d in [("train", train_df), ("val", val_df), ("test", test_df)]:
        counts = d["label"].value_counts().to_dict()
        rows.append(
            {
                "split": name,
                "rows": int(len(d)),
                "ham": int(counts.get("ham", 0)),
                "spam": int(counts.get("spam", 0)),
                "spam_rate": float((d["label"] == "spam").mean()),
                "unique_clean_text": int(d["clean_text"].nunique())
                if "clean_text" in d.columns
                else None,
            }
        )
    return pd.DataFrame(rows)


def clean_text_overlap(df_a: pd.DataFrame, df_b: pd.DataFrame) -> int:
    if "clean_text" not in df_a.columns or "clean_text" not in df_b.columns:
        return 0
    return int(len(set(df_a["clean_text"]) & set(df_b["clean_text"])))
