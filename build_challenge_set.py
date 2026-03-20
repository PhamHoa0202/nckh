# -*- coding: utf-8 -*-

import argparse

import pandas as pd

from data_loader import load_label_text_csv
from preprocess import clean_text


def _sample(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    if len(df) <= n:
        return df.copy()
    return df.sample(n=n, random_state=seed, replace=False).copy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, default="data/sms.csv")
    parser.add_argument("--out_path", type=str, default="data/challenge.csv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ham_url_n", type=int, default=200)
    parser.add_argument("--spam_no_url_n", type=int, default=200)
    parser.add_argument("--random_n", type=int, default=400)
    args = parser.parse_args()

    df = load_label_text_csv(args.data_path)
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df["text"] = df["text"].astype(str)
    df = df[df["label"].isin(["ham", "spam"])].copy()
    df["clean_text"] = df["text"].apply(clean_text)

    has_url = df["clean_text"].str.contains("<URL>", regex=False)
    ham_url = df[(df["label"] == "ham") & has_url]
    spam_no_url = df[(df["label"] == "spam") & (~has_url)]

    part_ham_url = _sample(ham_url, args.ham_url_n, args.seed)
    part_spam_no_url = _sample(spam_no_url, args.spam_no_url_n, args.seed + 1)

    used_idx = set(part_ham_url.index) | set(part_spam_no_url.index)
    remain = df[~df.index.isin(used_idx)]
    part_random = _sample(remain, args.random_n, args.seed + 2)

    out = pd.concat([part_ham_url, part_spam_no_url, part_random], ignore_index=True)
    out = out.sample(frac=1.0, random_state=args.seed + 3).reset_index(drop=True)

    out[["label", "text"]].to_csv(args.out_path, index=False, encoding="utf-8-sig")

    print("saved:", args.out_path)
    print("rows:", len(out))
    print("label_counts:", out["label"].value_counts().to_dict())
    print("ham_url_rows:", int((out["label"].eq("ham") & out["clean_text"].str.contains("<URL>", regex=False)).sum()))
    print("spam_no_url_rows:", int((out["label"].eq("spam") & (~out["clean_text"].str.contains("<URL>", regex=False))).sum()))


if __name__ == "__main__":
    main()
