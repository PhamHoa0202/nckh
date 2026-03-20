# train_phobert.py
# -*- coding: utf-8 -*-

import argparse
import gc
import inspect
import json
import os

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)

from data_loader import load_label_text_csv
from preprocess import clean_text
from split_utils import clean_text_overlap, split_dataset, split_summary


LABEL2ID = {"ham": 0, "spam": 1}
ID2LABEL = {0: "ham", 1: "spam"}


def load_and_prepare(csv_path: str) -> pd.DataFrame:
    df = load_label_text_csv(csv_path)
    if "label" not in df.columns or "text" not in df.columns:
        raise ValueError("CSV must contain columns: label,text")

    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df["text"] = df["text"].astype(str)
    df = df[df["label"].isin(["spam", "ham"])].copy()
    df["clean_text"] = df["text"].apply(clean_text)
    df["label_id"] = df["label"].map(LABEL2ID).astype(int)
    return df


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, preds)
    prec, rec, f1, _ = precision_recall_fscore_support(
        labels, preds, average="binary", pos_label=1, zero_division=0
    )
    _ = confusion_matrix(labels, preds, labels=[0, 1])
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}


def suggest_safe_batch_size(requested_batch_size: int) -> int:
    if not torch.cuda.is_available():
        return requested_batch_size

    total_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    if total_gb <= 4.5:
        safe_batch = 8
    elif total_gb <= 8.5:
        safe_batch = 16
    elif total_gb <= 12.5:
        safe_batch = 24
    else:
        safe_batch = requested_batch_size

    if requested_batch_size > safe_batch:
        print(
            f"[WARN] GPU memory ~{total_gb:.1f}GB. "
            f"Auto-reducing batch size from {requested_batch_size} to {safe_batch}."
        )
        return safe_batch
    return requested_batch_size


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, default="data/sms.csv")
    parser.add_argument("--model_name", type=str, default="vinai/phobert-base")
    parser.add_argument("--out_dir", type=str, default="models/phobert_model")
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--grad_accum_steps", type=int, default=1)
    parser.add_argument(
        "--split_mode",
        type=str,
        default="stratified",
        choices=["stratified", "group"],
        help="stratified: standard random split, group: no clean_text overlap",
    )
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    set_seed(args.seed)
    if torch.cuda.is_available():
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        props = torch.cuda.get_device_properties(0)
        print(f"Using GPU: {props.name} ({props.total_memory / (1024**3):.1f} GB VRAM)")

    df = load_and_prepare(args.data_path)
    train_df, val_df, test_df = split_dataset(df, seed=args.seed, mode=args.split_mode)

    print("\n=== Split Summary ===")
    print(split_summary(train_df, val_df, test_df).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(
        "clean_text overlap (train-val/train-test/val-test):",
        clean_text_overlap(train_df, val_df),
        clean_text_overlap(train_df, test_df),
        clean_text_overlap(val_df, test_df),
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=False)

    def tokenize_fn(batch):
        return tokenizer(
            batch["clean_text"],
            truncation=True,
            max_length=args.max_length,
            padding="max_length",
        )

    train_ds = Dataset.from_pandas(
        train_df[["clean_text", "label_id"]].rename(columns={"label_id": "labels"})
    )
    val_ds = Dataset.from_pandas(
        val_df[["clean_text", "label_id"]].rename(columns={"label_id": "labels"})
    )
    test_ds = Dataset.from_pandas(
        test_df[["clean_text", "label_id"]].rename(columns={"label_id": "labels"})
    )

    train_ds = train_ds.map(tokenize_fn, batched=True)
    val_ds = val_ds.map(tokenize_fn, batched=True)
    test_ds = test_ds.map(tokenize_fn, batched=True)

    cols = ["input_ids", "attention_mask", "labels"]
    train_ds.set_format(type="torch", columns=cols)
    val_ds.set_format(type="torch", columns=cols)
    test_ds.set_format(type="torch", columns=cols)

    requested_batch_size = max(1, int(args.batch_size))
    current_batch_size = suggest_safe_batch_size(requested_batch_size)
    effective_batch_size = current_batch_size
    trainer = None

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    use_fp16 = torch.cuda.is_available() and not use_bf16
    training_arg_params = inspect.signature(TrainingArguments.__init__).parameters

    while True:
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            model = AutoModelForSequenceClassification.from_pretrained(
                args.model_name,
                num_labels=2,
                id2label=ID2LABEL,
                label2id=LABEL2ID,
            )
            if torch.cuda.is_available():
                model.gradient_checkpointing_enable()

            train_args_kwargs = dict(
                output_dir=args.out_dir,
                save_strategy="epoch",
                logging_strategy="steps",
                logging_steps=50,
                learning_rate=args.lr,
                per_device_train_batch_size=current_batch_size,
                per_device_eval_batch_size=current_batch_size,
                gradient_accumulation_steps=max(1, int(args.grad_accum_steps)),
                num_train_epochs=args.epochs,
                weight_decay=0.01,
                load_best_model_at_end=True,
                metric_for_best_model="f1",
                greater_is_better=True,
                save_total_limit=2,
            )
            if "overwrite_output_dir" in training_arg_params:
                train_args_kwargs["overwrite_output_dir"] = True
            if "fp16" in training_arg_params:
                train_args_kwargs["fp16"] = use_fp16
            if "bf16" in training_arg_params:
                train_args_kwargs["bf16"] = use_bf16
            if "gradient_checkpointing" in training_arg_params:
                train_args_kwargs["gradient_checkpointing"] = torch.cuda.is_available()
            if "dataloader_pin_memory" in training_arg_params:
                train_args_kwargs["dataloader_pin_memory"] = torch.cuda.is_available()
            if "report_to" in training_arg_params:
                train_args_kwargs["report_to"] = "none"
            eval_arg_name = (
                "evaluation_strategy"
                if "evaluation_strategy" in training_arg_params
                else "eval_strategy"
            )
            train_args_kwargs[eval_arg_name] = "epoch"
            training_args = TrainingArguments(**train_args_kwargs)

            trainer_kwargs = dict(
                model=model,
                args=training_args,
                train_dataset=train_ds,
                eval_dataset=val_ds,
                compute_metrics=compute_metrics,
                callbacks=[EarlyStoppingCallback(early_stopping_patience=args.patience)],
            )
            trainer_init_params = inspect.signature(Trainer.__init__).parameters
            if "tokenizer" in trainer_init_params:
                trainer_kwargs["tokenizer"] = tokenizer
            elif "processing_class" in trainer_init_params:
                trainer_kwargs["processing_class"] = tokenizer

            trainer = Trainer(**trainer_kwargs)
            trainer.train()
            effective_batch_size = current_batch_size
            break
        except (torch.OutOfMemoryError, RuntimeError) as e:
            message = str(e).lower()
            is_oom = isinstance(e, torch.OutOfMemoryError) or "out of memory" in message
            if not is_oom:
                raise

            next_batch_size = current_batch_size // 2
            print(f"\n[WARN] CUDA OOM at batch_size={current_batch_size}.")
            if next_batch_size < 1:
                raise RuntimeError(
                    "Training failed: CUDA OOM even at batch_size=1. "
                    "Try lower max_length or use a smaller base model."
                ) from e

            print(f"[WARN] Retrying training with batch_size={next_batch_size} ...")
            current_batch_size = next_batch_size
            try:
                del trainer
            except Exception:
                pass
            try:
                del model
            except Exception:
                pass
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print("\n=== Best model saved (load_best_model_at_end=True) ===")
    trainer.save_model(args.out_dir)
    tokenizer.save_pretrained(args.out_dir)

    test_metrics = trainer.evaluate(test_ds)
    print("\n=== Test metrics ===")
    for k in ["eval_accuracy", "eval_precision", "eval_recall", "eval_f1"]:
        if k in test_metrics:
            print(f"{k}: {test_metrics[k]:.4f}")

    meta = {
        "data_path": args.data_path,
        "model_name": args.model_name,
        "seed": args.seed,
        "split_mode": args.split_mode,
        "rows": int(len(df)),
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
        "max_length": args.max_length,
        "epochs": args.epochs,
        "batch_size": requested_batch_size,
        "effective_batch_size": effective_batch_size,
        "grad_accum_steps": max(1, int(args.grad_accum_steps)),
        "lr": args.lr,
    }
    meta_path = os.path.join(args.out_dir, "training_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"\nSaved PhoBERT model to: {args.out_dir}")
    print(f"Requested batch size: {requested_batch_size}, effective batch size: {effective_batch_size}")
    print(f"Saved meta: {meta_path}")


if __name__ == "__main__":
    main()
