# -*- coding: utf-8 -*-

import argparse
import json

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from data_loader import load_label_text_csv
from preprocess import clean_text
from split_utils import clean_text_overlap, split_dataset, split_summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, default="data/sms.csv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--split_mode",
        type=str,
        default="stratified",
        choices=["stratified", "group"],
    )
    parser.add_argument("--out_json", type=str, default="")
    args = parser.parse_args()

    df = load_label_text_csv(args.data_path)
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df["text"] = df["text"].astype(str)
    df = df[df["label"].isin(["spam", "ham"])].copy()
    df["clean_text"] = df["text"].apply(clean_text)

    train_df, val_df, test_df = split_dataset(df, seed=args.seed, mode=args.split_mode)
    summary_df = split_summary(train_df, val_df, test_df)

    dup_ratio = 1.0 - (df["clean_text"].nunique() / len(df))
    overlap_train_test = clean_text_overlap(train_df, test_df)
    overlap_train_val = clean_text_overlap(train_df, val_df)
    overlap_val_test = clean_text_overlap(val_df, test_df)

    spam_mask = df["label"] == "spam"
    ham_mask = df["label"] == "ham"
    has_url = df["clean_text"].str.contains("<URL>", regex=False)
    has_phone = df["clean_text"].str.contains("<PHONE>", regex=False)
    has_money = df["clean_text"].str.contains("<MONEY>", regex=False)

    url_spam_rate = float(has_url[spam_mask].mean()) if spam_mask.any() else 0.0
    url_ham_rate = float(has_url[ham_mask].mean()) if ham_mask.any() else 0.0
    phone_spam_rate = float(has_phone[spam_mask].mean()) if spam_mask.any() else 0.0
    phone_ham_rate = float(has_phone[ham_mask].mean()) if ham_mask.any() else 0.0
    money_spam_rate = float(has_money[spam_mask].mean()) if spam_mask.any() else 0.0
    money_ham_rate = float(has_money[ham_mask].mean()) if ham_mask.any() else 0.0

    # Simple shortcut baseline: URL => spam
    y_true = test_df["label"]
    y_pred = test_df["clean_text"].str.contains("<URL>", regex=False).map(
        {True: "spam", False: "ham"}
    )
    rule_acc = float(accuracy_score(y_true, y_pred))
    rule_f1 = float(
        f1_score((y_true == "spam").astype(int), (y_pred == "spam").astype(int))
    )

    print("\n=== Dataset Audit ===")
    print(f"rows: {len(df)}")
    print(f"dup_ratio_clean_text: {dup_ratio:.4f}")
    print(f"split_mode: {args.split_mode}")
    print(summary_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(
        "overlap(clean_text) train-val/test:",
        overlap_train_val,
        overlap_train_test,
        overlap_val_test,
    )
    print(f"url_spam_rate: {url_spam_rate:.4f}, url_ham_rate: {url_ham_rate:.4f}")
    print(f"phone_spam_rate: {phone_spam_rate:.4f}, phone_ham_rate: {phone_ham_rate:.4f}")
    print(f"money_spam_rate: {money_spam_rate:.4f}, money_ham_rate: {money_ham_rate:.4f}")
    print(f"url_rule_test_acc: {rule_acc:.4f}, url_rule_test_f1: {rule_f1:.4f}")

    if args.out_json:
        payload = {
            "rows": int(len(df)),
            "dup_ratio_clean_text": dup_ratio,
            "split_mode": args.split_mode,
            "split_summary": summary_df.to_dict(orient="records"),
            "overlap_clean_text": {
                "train_val": overlap_train_val,
                "train_test": overlap_train_test,
                "val_test": overlap_val_test,
            },
            "pattern_rates": {
                "url_spam_rate": url_spam_rate,
                "url_ham_rate": url_ham_rate,
                "phone_spam_rate": phone_spam_rate,
                "phone_ham_rate": phone_ham_rate,
                "money_spam_rate": money_spam_rate,
                "money_ham_rate": money_ham_rate,
            },
            "url_rule_on_test": {"accuracy": rule_acc, "f1": rule_f1},
        }
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print(f"saved audit json: {args.out_json}")


if __name__ == "__main__":
    main()
