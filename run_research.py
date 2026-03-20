# run_research.py
# -*- coding: utf-8 -*-

import argparse
import os
import subprocess
import sys


def run_cmd(cmd):
    print("\n>>>", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--python_bin", type=str, default=sys.executable)
    parser.add_argument("--data_path", type=str, default="data/sms.csv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--split_mode",
        type=str,
        default="group",
        choices=["stratified", "group"],
    )
    parser.add_argument("--tag", type=str, default="research")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum_steps", type=int, default=1)
    parser.add_argument("--skip_phobert", action="store_true")
    parser.add_argument("--base_phobert_model", type=str, default="models/phobert_model")
    args = parser.parse_args()

    os.makedirs("models", exist_ok=True)

    tfidf_out = f"models/tfidf_{args.tag}.pkl"
    phobert_out = f"models/phobert_{args.tag}"
    eval_out = f"models/eval_{args.tag}"
    audit_json = f"models/audit_{args.tag}.json"

    run_cmd(
        [
            args.python_bin,
            "analyze_dataset.py",
            "--data_path",
            args.data_path,
            "--seed",
            str(args.seed),
            "--split_mode",
            args.split_mode,
            "--out_json",
            audit_json,
        ]
    )

    run_cmd(
        [
            args.python_bin,
            "train_tfidf.py",
            "--data_path",
            args.data_path,
            "--model_out",
            tfidf_out,
            "--seed",
            str(args.seed),
            "--split_mode",
            args.split_mode,
        ]
    )

    if not args.skip_phobert:
        run_cmd(
            [
                args.python_bin,
                "train_phobert.py",
                "--data_path",
                args.data_path,
                "--model_name",
                args.base_phobert_model,
                "--out_dir",
                phobert_out,
                "--epochs",
                str(args.epochs),
                "--batch_size",
                str(args.batch_size),
                "--grad_accum_steps",
                str(args.grad_accum_steps),
                "--seed",
                str(args.seed),
                "--split_mode",
                args.split_mode,
            ]
        )

    phobert_dir = phobert_out if not args.skip_phobert else args.base_phobert_model
    run_cmd(
        [
            args.python_bin,
            "evaluate.py",
            "--data_path",
            args.data_path,
            "--tfidf_path",
            tfidf_out,
            "--phobert_dir",
            phobert_dir,
            "--out_dir",
            eval_out,
            "--seed",
            str(args.seed),
            "--split_mode",
            args.split_mode,
        ]
    )

    print("\n=== Done ===")
    print("audit:", audit_json)
    print("tfidf:", tfidf_out)
    print("phobert:", phobert_dir)
    print("eval:", eval_out)


if __name__ == "__main__":
    main()
