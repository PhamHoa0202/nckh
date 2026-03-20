# evaluate.py
# -*- coding: utf-8 -*-

import argparse
import json
import os
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from data_loader import load_label_text_csv
from preprocess import clean_text
from split_utils import split_dataset


def load_eval_df(
    data_path: str,
    seed: int,
    split_mode: str,
    test_path: str = "",
):
    if test_path:
        df = load_label_text_csv(test_path)
    else:
        df = load_label_text_csv(data_path)
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df["text"] = df["text"].astype(str)
    df = df[df["label"].isin(["spam", "ham"])].copy()
    df["clean_text"] = df["text"].apply(clean_text)

    if test_path:
        return df.reset_index(drop=True)

    _, _, test_df = split_dataset(df, seed=seed, mode=split_mode)
    return test_df.reset_index(drop=True)


def metrics_from_preds(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", pos_label="spam", zero_division=0
    )
    _, _, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=["ham", "spam"])
    return acc, prec, rec, f1, macro_f1, cm


def plot_cm(cm, title: str, out_path: str):
    fig = plt.figure()
    plt.imshow(cm)
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.xticks([0, 1], ["ham", "spam"])
    plt.yticks([0, 1], ["ham", "spam"])
    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


@torch.inference_mode()
def phobert_predict(
    phobert_dir: str,
    texts: list[str],
    threshold: float = 0.5,
    max_length: int = 256,
    batch_size: int = 32,
):
    tokenizer = AutoTokenizer.from_pretrained(phobert_dir, use_fast=False)
    model = AutoModelForSequenceClassification.from_pretrained(phobert_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    probs_spam = []
    preds = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        enc = tokenizer(
            batch,
            truncation=True,
            max_length=max_length,
            padding=True,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        logits = model(**enc).logits
        p = torch.softmax(logits, dim=-1)[:, 1]
        probs = p.detach().cpu().numpy()
        probs_spam.extend(probs.tolist())
        preds.extend((probs >= threshold).astype(np.int64).tolist())

    pred_labels = ["spam" if x == 1 else "ham" for x in preds]
    return pred_labels, np.array(probs_spam)


def tfidf_predict(tfidf_path: str, texts: list[str], threshold: float = 0.5):
    with open(tfidf_path, "rb") as f:
        model = pickle.load(f)
    classes = list(model.classes_)
    spam_idx = classes.index("spam")
    probs = model.predict_proba(texts)[:, spam_idx]
    preds = np.where(probs >= threshold, "spam", "ham")
    return preds.tolist(), probs


def save_error_csv(
    df: pd.DataFrame,
    y_pred: list[str],
    probs: np.ndarray,
    out_path: str,
):
    out_df = df.copy()
    out_df["pred"] = y_pred
    out_df["probability_spam"] = probs
    err_df = out_df[out_df["label"] != out_df["pred"]].copy()
    err_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    return int(len(err_df))


def evaluate_on_df(
    eval_df: pd.DataFrame,
    tfidf_path: str,
    phobert_dir: str,
    tfidf_threshold: float,
    phobert_threshold: float,
):
    x_eval = eval_df["clean_text"].tolist()
    y_eval = eval_df["label"].tolist()

    tfidf_pred, tfidf_probs = tfidf_predict(
        tfidf_path=tfidf_path, texts=x_eval, threshold=tfidf_threshold
    )
    tfidf_acc, tfidf_prec, tfidf_rec, tfidf_f1, tfidf_macro_f1, tfidf_cm = metrics_from_preds(
        y_eval, tfidf_pred
    )

    ph_pred, ph_probs = phobert_predict(
        phobert_dir=phobert_dir,
        texts=x_eval,
        threshold=phobert_threshold,
    )
    ph_acc, ph_prec, ph_rec, ph_f1, ph_macro_f1, ph_cm = metrics_from_preds(y_eval, ph_pred)

    table = pd.DataFrame(
        [
            ["TF-IDF + LR", tfidf_acc, tfidf_prec, tfidf_rec, tfidf_f1, tfidf_macro_f1],
            ["PhoBERT", ph_acc, ph_prec, ph_rec, ph_f1, ph_macro_f1],
        ],
        columns=["Model", "Accuracy", "Precision", "Recall", "F1", "MacroF1"],
    )

    payload = {
        "table": table,
        "tfidf": {
            "pred": tfidf_pred,
            "probs": tfidf_probs,
            "cm": tfidf_cm,
        },
        "phobert": {
            "pred": ph_pred,
            "probs": ph_probs,
            "cm": ph_cm,
        },
    }
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, default="data/sms.csv")
    parser.add_argument("--test_path", type=str, default="")
    parser.add_argument("--challenge_path", type=str, default="")
    parser.add_argument("--tfidf_path", type=str, default="models/tfidf_model.pkl")
    parser.add_argument("--phobert_dir", type=str, default="models/phobert_model")
    parser.add_argument("--out_dir", type=str, default="models/eval_outputs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--split_mode",
        type=str,
        default="stratified",
        choices=["stratified", "group"],
    )
    parser.add_argument("--tfidf_threshold", type=float, default=0.5)
    parser.add_argument("--phobert_threshold", type=float, default=0.5)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    test_df = load_eval_df(
        data_path=args.data_path,
        seed=args.seed,
        split_mode=args.split_mode,
        test_path=args.test_path,
    )
    result = evaluate_on_df(
        eval_df=test_df,
        tfidf_path=args.tfidf_path,
        phobert_dir=args.phobert_dir,
        tfidf_threshold=args.tfidf_threshold,
        phobert_threshold=args.phobert_threshold,
    )

    print("\n=== Comparison (Primary Eval Set) ===")
    print(result["table"].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # Save artifacts
    table_csv = os.path.join(args.out_dir, "metrics_primary.csv")
    result["table"].to_csv(table_csv, index=False)

    plot_cm(
        result["tfidf"]["cm"],
        "TF-IDF + LR Confusion Matrix",
        os.path.join(args.out_dir, "cm_tfidf.png"),
    )
    plot_cm(
        result["phobert"]["cm"],
        "PhoBERT Confusion Matrix",
        os.path.join(args.out_dir, "cm_phobert.png"),
    )

    tfidf_err = save_error_csv(
        df=test_df,
        y_pred=result["tfidf"]["pred"],
        probs=result["tfidf"]["probs"],
        out_path=os.path.join(args.out_dir, "errors_tfidf_primary.csv"),
    )
    ph_err = save_error_csv(
        df=test_df,
        y_pred=result["phobert"]["pred"],
        probs=result["phobert"]["probs"],
        out_path=os.path.join(args.out_dir, "errors_phobert_primary.csv"),
    )

    payload = {
        "split_mode": args.split_mode,
        "seed": args.seed,
        "test_path": args.test_path,
        "rows_primary": int(len(test_df)),
        "metrics_primary": result["table"].to_dict(orient="records"),
        "errors_primary": {
            "tfidf": tfidf_err,
            "phobert": ph_err,
        },
    }

    # Optional challenge set
    if args.challenge_path:
        challenge_df = load_eval_df(
            data_path=args.data_path,
            seed=args.seed,
            split_mode=args.split_mode,
            test_path=args.challenge_path,
        )
        ch_result = evaluate_on_df(
            eval_df=challenge_df,
            tfidf_path=args.tfidf_path,
            phobert_dir=args.phobert_dir,
            tfidf_threshold=args.tfidf_threshold,
            phobert_threshold=args.phobert_threshold,
        )
        print("\n=== Comparison (Challenge Set) ===")
        print(ch_result["table"].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        ch_result["table"].to_csv(os.path.join(args.out_dir, "metrics_challenge.csv"), index=False)

        ch_tfidf_err = save_error_csv(
            df=challenge_df,
            y_pred=ch_result["tfidf"]["pred"],
            probs=ch_result["tfidf"]["probs"],
            out_path=os.path.join(args.out_dir, "errors_tfidf_challenge.csv"),
        )
        ch_ph_err = save_error_csv(
            df=challenge_df,
            y_pred=ch_result["phobert"]["pred"],
            probs=ch_result["phobert"]["probs"],
            out_path=os.path.join(args.out_dir, "errors_phobert_challenge.csv"),
        )
        payload["rows_challenge"] = int(len(challenge_df))
        payload["metrics_challenge"] = ch_result["table"].to_dict(orient="records")
        payload["errors_challenge"] = {
            "tfidf": ch_tfidf_err,
            "phobert": ch_ph_err,
        }

    report_json = os.path.join(args.out_dir, "eval_report.json")
    with open(report_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"\nSaved metrics: {table_csv}")
    print(f"Saved report: {report_json}")
    print(f"Saved confusion matrices and error CSVs in: {args.out_dir}")


if __name__ == "__main__":
    main()
