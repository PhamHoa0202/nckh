# -*- coding: utf-8 -*-

import csv

import pandas as pd
from pandas.errors import ParserError


def _row_to_record(row: list[str]):
    if not row or len(row) < 2:
        return None
    label = str(row[0]).strip()
    text = ",".join(row[1:]).strip()
    if not label and not text:
        return None
    return {"label": label, "text": text}


def _read_csv_relaxed(csv_path: str) -> pd.DataFrame:
    records = []
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        first_row = next(reader, None)
        if first_row is None:
            return pd.DataFrame(columns=["label", "text"])

        # If the first row is not a header, treat it as data.
        if not (
            len(first_row) >= 2
            and str(first_row[0]).strip().lower() == "label"
            and str(first_row[1]).strip().lower() == "text"
        ):
            rec = _row_to_record(first_row)
            if rec is not None:
                records.append(rec)

        for row in reader:
            rec = _row_to_record(row)
            if rec is not None:
                records.append(rec)

    return pd.DataFrame.from_records(records, columns=["label", "text"])


def load_label_text_csv(csv_path: str) -> pd.DataFrame:
    """
    Load dataset with required columns: label, text.
    Falls back to a relaxed parser when the CSV has unquoted commas in text.
    """
    try:
        df = pd.read_csv(csv_path)
        if "label" in df.columns and "text" in df.columns:
            return df[["label", "text"]].copy()
    except ParserError:
        pass

    return _read_csv_relaxed(csv_path)
