# train_tfidf.py
# -*- coding: utf-8 -*-

import argparse
import json
import os
import pickle

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.pipeline import Pipeline

from data_loader import load_label_text_csv
from preprocess import clean_text
from split_utils import clean_text_overlap, split_dataset, split_summary


def load_data(csv_path: str) -> pd.DataFrame:
    df = load_label_text_csv(csv_path)
    if "label" not in df.columns or "text" not in df.columns:
        raise ValueError("CSV must contain columns: label,text")
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df["text"] = df["text"].astype(str)
    df = df[df["label"].isin(["spam", "ham"])].copy()
    df["clean_text"] = df["text"].apply(clean_text)
    return df


def eval_metrics(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", pos_label="spam", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=["ham", "spam"])
    return acc, prec, rec, f1, cm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, default="data/sms.csv")
    parser.add_argument("--model_out", type=str, default="models/tfidf_model.pkl")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--split_mode",
        type=str,
        default="stratified",
        choices=["stratified", "group"],
        help="stratified: standard random split, group: no clean_text overlap",
    )
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.model_out), exist_ok=True)

    df = load_data(args.data_path)
    train_df, val_df, test_df = split_dataset(df, seed=args.seed, mode=args.split_mode)

    print("\n=== Split Summary ===")
    print(split_summary(train_df, val_df, test_df).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(
        "clean_text overlap (train-val/train-test/val-test):",
        clean_text_overlap(train_df, val_df),
        clean_text_overlap(train_df, test_df),
        clean_text_overlap(val_df, test_df),
    )

    X_train, y_train = train_df["clean_text"].values, train_df["label"].values
    X_val, y_val = val_df["clean_text"].values, val_df["label"].values
    X_test, y_test = test_df["clean_text"].values, test_df["label"].values

    pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.95)),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
        ]
    )

    pipeline.fit(X_train, y_train)

    # Validation
    y_val_pred = pipeline.predict(X_val)
    acc, prec, rec, f1, cm = eval_metrics(y_val, y_val_pred)
    print("=== Validation ===")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1       : {f1:.4f}")
    print("Confusion Matrix (rows=true [ham, spam], cols=pred [ham, spam]):")
    print(cm)
    print("\nClassification report:")
    print(classification_report(y_val, y_val_pred, digits=4))

    # Test
    y_test_pred = pipeline.predict(X_test)
    acc, prec, rec, f1, cm = eval_metrics(y_test, y_test_pred)
    print("\n=== Test ===")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1       : {f1:.4f}")
    print("Confusion Matrix (rows=true [ham, spam], cols=pred [ham, spam]):")
    print(cm)

    with open(args.model_out, "wb") as f:
        pickle.dump(pipeline, f)

    meta = {
        "data_path": args.data_path,
        "seed": args.seed,
        "split_mode": args.split_mode,
        "rows": int(len(df)),
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
    }
    meta_path = args.model_out + ".meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"\nSaved: {args.model_out}")
    print(f"Saved meta: {meta_path}")


if __name__ == "__main__":
    main()
