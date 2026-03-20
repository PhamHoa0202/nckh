# inference.py
# -*- coding: utf-8 -*-

import argparse
import os
import pickle
from typing import Dict, Optional

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from preprocess import clean_text


class SpamDetector:
    """
    Inference pipeline:
      text -> clean_text -> probability spam

    backends:
      - tfidf: sklearn pipeline pickle
      - phobert: transformers model directory
    """

    def __init__(
        self,
        backend: str = "tfidf",
        tfidf_path: str = "models/tfidf_model.pkl",
        phobert_dir: str = "models/phobert_model",
        max_length: int = 256,
        threshold: float = 0.5,
    ):
        self.backend = backend
        self.tfidf_path = tfidf_path
        self.phobert_dir = phobert_dir
        self.max_length = max_length
        self.threshold = threshold

        self._tfidf_model = None
        self._tokenizer = None
        self._phobert_model = None
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if backend == "tfidf":
            self._load_tfidf()
        elif backend == "phobert":
            self._load_phobert()
        else:
            raise ValueError("backend must be 'tfidf' or 'phobert'")

    def _load_tfidf(self):
        if not os.path.isfile(self.tfidf_path):
            raise FileNotFoundError(f"TF-IDF model not found: {self.tfidf_path}")
        with open(self.tfidf_path, "rb") as f:
            self._tfidf_model = pickle.load(f)

    def _load_phobert(self):
        if not os.path.isdir(self.phobert_dir):
            raise FileNotFoundError(f"PhoBERT directory not found: {self.phobert_dir}")
        self._tokenizer = AutoTokenizer.from_pretrained(self.phobert_dir, use_fast=False)
        self._phobert_model = AutoModelForSequenceClassification.from_pretrained(
            self.phobert_dir
        )
        self._phobert_model.to(self._device).eval()

    def _predict_proba_spam(self, cleaned: str) -> float:
        if self.backend == "tfidf":
            proba = self._tfidf_model.predict_proba([cleaned])[0]
            classes = list(self._tfidf_model.classes_)
            spam_idx = classes.index("spam")
            return float(proba[spam_idx])

        with torch.inference_mode():
            enc = self._tokenizer(
                cleaned,
                truncation=True,
                max_length=self.max_length,
                padding="max_length",
                return_tensors="pt",
            )
            enc = {k: v.to(self._device) for k, v in enc.items()}
            logits = self._phobert_model(**enc).logits
            p_spam = torch.softmax(logits, dim=-1)[0, 1].detach().cpu().item()
            return float(p_spam)

    def predict(self, text: str, threshold: Optional[float] = None) -> Dict:
        cleaned = clean_text(text)
        p_spam = self._predict_proba_spam(cleaned)
        used_threshold = self.threshold if threshold is None else threshold
        label = "spam" if p_spam >= used_threshold else "ham"
        return {
            "backend": self.backend,
            "label": label,
            "probability_spam": p_spam,
            "threshold": float(used_threshold),
            "cleaned_text": cleaned,
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", type=str, default="tfidf", choices=["tfidf", "phobert"])
    parser.add_argument("--text", type=str, required=True)
    parser.add_argument("--tfidf_path", type=str, default="models/tfidf_model.pkl")
    parser.add_argument("--phobert_dir", type=str, default="models/phobert_model")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    detector = SpamDetector(
        backend=args.backend,
        tfidf_path=args.tfidf_path,
        phobert_dir=args.phobert_dir,
        threshold=args.threshold,
    )
    print(detector.predict(args.text))


if __name__ == "__main__":
    main()
