"""Unit tests (mocked DataFrames, no network) for prepare_ebnerd.py."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from scripts.prepare_ebnerd import (
    build_eval_set_from_frames,
    classify_engagement,
    format_candidate_summary,
    truncate_need_text,
)


def _make_mock_articles(count: int = 30) -> pd.DataFrame:
    rows = []
    for aid in range(1, count + 1):
        rows.append(
            {
                "article_id": aid,
                "title": f"Headline number {aid} on society and economy",
                "subtitle": (
                    f"Detailed subtitle for article {aid} giving clear editorial context beyond sixty chars."
                    if aid % 2 == 0
                    else "Short sub"
                ),
                "body": f"Body paragraph for article {aid}. Additional context about local events and industry updates.",
                "category_str": ["nyheder", "sport", "krimi"][aid % 3],
                "published_time": pd.Timestamp(f"2026-11-{(aid % 28) + 1:02d}T10:00:00"),
            }
        )
    return pd.DataFrame(rows)


def test_bucket_classification_boundaries() -> None:
    assert classify_engagement(30.0, 50.0) == "deep_read"
    assert classify_engagement(45.0, 85.0) == "deep_read"
    assert classify_engagement(30.0, 49.9) == "moderate"
    assert classify_engagement(29.9, 90.0) == "moderate"
    assert classify_engagement(10.0, 10.0) == "moderate"
    assert classify_engagement(9.99, 100.0) == "quick_bounce"
    assert classify_engagement(0.0, 0.0) == "quick_bounce"


def test_summary_and_need_text_truncation() -> None:
    short_sub_summary = format_candidate_summary(
        "Short",
        "First sentence of body text. " + ("Extra word " * 60),
        max_summary_chars=120,
    )
    assert len(short_sub_summary) <= 120
    assert short_sub_summary.startswith("Short First sentence")

    long_sub = "This subtitle already exceeds sixty characters cleanly without needing any body text added."
    long_sub_summary = format_candidate_summary(long_sub, "Ignored body phrase", max_summary_chars=350)
    assert "Ignored body phrase" not in long_sub_summary
    assert len(long_sub_summary) <= 350

    long_need = truncate_need_text(
        ["nyheder", "sport", "krimi"],
        [f"Very long historical article title number {i} about news" for i in range(15)],
        max_chars=600,
    )
    assert len(long_need) <= 600


def test_eligibility_filters_dedup_determinism_shortfall_and_manifest_safety() -> None:
    articles_df = _make_mock_articles(30)
    history_rows = [
        # User 1..12: valid >= 5 history items
        *[
            {
                "user_id": uid,
                "article_id_fixed": [1, 2, 3, 4, 5, 6],
                "impression_time_fixed": [
                    pd.Timestamp(f"2026-11-0{k}T09:00:00") for k in range(1, 7)
                ],
            }
            for uid in range(1, 13)
        ],
        # User 99: insufficient history (4 < 5)
        {
            "user_id": 99,
            "article_id_fixed": [1, 2, 3, 4],
            "impression_time_fixed": [pd.Timestamp(f"2026-11-0{k}T09:00:00") for k in range(1, 5)],
        },
    ]
    history_df = pd.DataFrame(history_rows)

    inview_ok = [10, 11, 12, 13, 14, 15]
    beh_rows = [
        # Eligible users 1..10 (user 1 has two eligible impressions to test 1-per-user dedup)
        {
            "impression_id": 1001,
            "user_id": 1,
            "impression_time": pd.Timestamp("2026-11-20T12:00:00"),
            "article_ids_inview": inview_ok,
            "article_ids_clicked": [10],
            "next_read_time": 45.0,
            "next_scroll_percentage": 80.0,  # deep_read
        },
        {
            "impression_id": 1002,
            "user_id": 1,
            "impression_time": pd.Timestamp("2026-11-20T13:00:00"),
            "article_ids_inview": inview_ok,
            "article_ids_clicked": [11],
            "next_read_time": 40.0,
            "next_scroll_percentage": 75.0,  # duplicate user 1
        },
        # Users 2..5: quick_bounce; Users 6..10: moderate -> only 1 deep_read (triggers shortfall warning at size=6)
        *[
            {
                "impression_id": 1010 + uid,
                "user_id": uid,
                "impression_time": pd.Timestamp("2026-11-20T12:00:00"),
                "article_ids_inview": inview_ok,
                "article_ids_clicked": [12],
                "next_read_time": 4.0,
                "next_scroll_percentage": 15.0,
            }
            for uid in range(2, 6)
        ],
        *[
            {
                "impression_id": 1020 + uid,
                "user_id": uid,
                "impression_time": pd.Timestamp("2026-11-20T12:00:00"),
                "article_ids_inview": inview_ok,
                "article_ids_clicked": [13],
                "next_read_time": 20.0,
                "next_scroll_percentage": 60.0,
            }
            for uid in range(6, 11)
        ],
        # Ineligible: user 99 (< min_history)
        {
            "impression_id": 2001,
            "user_id": 99,
            "impression_time": pd.Timestamp("2026-11-20T12:00:00"),
            "article_ids_inview": inview_ok,
            "article_ids_clicked": [10],
            "next_read_time": 50.0,
            "next_scroll_percentage": 90.0,
        },
        # Ineligible: candidate bounds (< 5)
        {
            "impression_id": 2002,
            "user_id": 11,
            "impression_time": pd.Timestamp("2026-11-20T12:00:00"),
            "article_ids_inview": [10, 11, 12],
            "article_ids_clicked": [10],
            "next_read_time": 50.0,
            "next_scroll_percentage": 90.0,
        },
        # Ineligible: multi-click
        {
            "impression_id": 2003,
            "user_id": 11,
            "impression_time": pd.Timestamp("2026-11-20T12:00:00"),
            "article_ids_inview": inview_ok,
            "article_ids_clicked": [10, 11],
            "next_read_time": 50.0,
            "next_scroll_percentage": 90.0,
        },
        # Ineligible: missing next_scroll_percentage
        {
            "impression_id": 2004,
            "user_id": 12,
            "impression_time": pd.Timestamp("2026-11-20T12:00:00"),
            "article_ids_inview": inview_ok,
            "article_ids_clicked": [10],
            "next_read_time": 50.0,
            "next_scroll_percentage": np.nan,
        },
    ]
    beh_df = pd.DataFrame(beh_rows)

    eval1, manifest1, warns1 = build_eval_set_from_frames(
        articles_df,
        [("validation", beh_df, history_df)],
        primary_split="validation",
        size=6,
        seed=42,
    )
    eval2, _, _ = build_eval_set_from_frames(
        articles_df,
        [("validation", beh_df, history_df)],
        primary_split="validation",
        size=6,
        seed=42,
    )

    assert [i["impression_id"] for i in eval1["impressions"]] == [
        i["impression_id"] for i in eval2["impressions"]
    ]
    assert eval1["total_impressions"] == 6
    assert eval1["unique_users"] == 6
    assert len({i["user_id"] for i in eval1["impressions"]}) == 6
    assert any("shortfall" in w.lower() for w in warns1)

    drops = manifest1["drop_counts"]["validation"]
    assert drops["dropped_min_history"] == 1
    assert drops["dropped_candidate_bounds"] == 1
    assert drops["dropped_not_single_click"] == 1
    assert drops["dropped_missing_engagement"] == 1
    assert drops["dropped_duplicate_user_impressions"] == 1
    assert drops["unique_user_eligible"] == 10

    # Manifest must not contain article titles/summaries or user history titles
    manifest_text = json.dumps(manifest1)
    assert "Headline number" not in manifest_text
    assert "Short sub" not in manifest_text
    assert "Recent reads:" not in manifest_text
