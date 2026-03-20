# -*- coding: utf-8 -*-

import csv
import json
import os
import sqlite3
import unicodedata
from contextlib import closing
from datetime import datetime
from typing import Dict


VALID_LABELS = {"spam", "ham"}


def _utc_now_iso() -> str:
    return datetime.utcnow().replace(microsecond=0).isoformat() + "Z"


def _message_key(text: str) -> str:
    normalized = unicodedata.normalize("NFC", str(text or ""))
    return " ".join(normalized.split())


def init_feedback_store(db_path: str) -> None:
    directory = os.path.dirname(db_path)
    if directory:
        os.makedirs(directory, exist_ok=True)

    with closing(sqlite3.connect(db_path)) as conn:
        with conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS user_feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    message_key TEXT NOT NULL UNIQUE,
                    raw_text TEXT NOT NULL,
                    cleaned_text TEXT NOT NULL,
                    user_label TEXT NOT NULL CHECK(user_label IN ('spam', 'ham')),
                    mode TEXT NOT NULL,
                    predictions_json TEXT NOT NULL,
                    note TEXT NOT NULL DEFAULT '',
                    save_count INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )


def save_feedback(
    db_path: str,
    text: str,
    cleaned_text: str,
    user_label: str,
    mode: str,
    predictions: Dict,
    note: str = "",
) -> Dict:
    if user_label not in VALID_LABELS:
        raise ValueError("user_label must be 'spam' or 'ham'")

    init_feedback_store(db_path)

    now = _utc_now_iso()
    message_key = _message_key(text)
    predictions_json = json.dumps(predictions, ensure_ascii=False, sort_keys=True)
    note = str(note or "").strip()

    with closing(sqlite3.connect(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        with conn:
            existing = conn.execute(
                "SELECT id FROM user_feedback WHERE message_key = ?",
                (message_key,),
            ).fetchone()

            if existing:
                conn.execute(
                    """
                    UPDATE user_feedback
                    SET raw_text = ?,
                        cleaned_text = ?,
                        user_label = ?,
                        mode = ?,
                        predictions_json = ?,
                        note = ?,
                        save_count = save_count + 1,
                        updated_at = ?
                    WHERE message_key = ?
                    """,
                    (
                        text,
                        cleaned_text,
                        user_label,
                        mode,
                        predictions_json,
                        note,
                        now,
                        message_key,
                    ),
                )
                row = conn.execute(
                    """
                    SELECT id, user_label, save_count, updated_at
                    FROM user_feedback
                    WHERE message_key = ?
                    """,
                    (message_key,),
                ).fetchone()
            else:
                cursor = conn.execute(
                    """
                    INSERT INTO user_feedback (
                        message_key,
                        raw_text,
                        cleaned_text,
                        user_label,
                        mode,
                        predictions_json,
                        note,
                        created_at,
                        updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        message_key,
                        text,
                        cleaned_text,
                        user_label,
                        mode,
                        predictions_json,
                        note,
                        now,
                        now,
                    ),
                )
                row = conn.execute(
                    """
                    SELECT id, user_label, save_count, updated_at
                    FROM user_feedback
                    WHERE id = ?
                    """,
                    (cursor.lastrowid,),
                ).fetchone()

    return dict(row)


def export_feedback_dataset(db_path: str, output_path: str) -> int:
    init_feedback_store(db_path)

    directory = os.path.dirname(output_path)
    if directory:
        os.makedirs(directory, exist_ok=True)

    with closing(sqlite3.connect(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT user_label AS label, raw_text AS text
            FROM user_feedback
            ORDER BY updated_at DESC, id DESC
            """
        ).fetchall()

    with open(output_path, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=["label", "text"])
        writer.writeheader()
        for row in rows:
            writer.writerow(dict(row))

    return len(rows)


def get_feedback_stats(db_path: str) -> Dict:
    init_feedback_store(db_path)

    with closing(sqlite3.connect(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total,
                COALESCE(SUM(CASE WHEN user_label = 'spam' THEN 1 ELSE 0 END), 0) AS spam,
                COALESCE(SUM(CASE WHEN user_label = 'ham' THEN 1 ELSE 0 END), 0) AS ham,
                MAX(updated_at) AS last_updated
            FROM user_feedback
            """
        ).fetchone()

    return dict(row)
