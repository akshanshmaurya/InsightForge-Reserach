"""Download, inspect, and build a stratified offline evaluation set from EB-NeRD demo."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import random
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import zipfile

import httpx
import numpy as np
import pandas as pd

BACKEND_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.agents.text_utils import clean_text
from scripts.build_pool import normalize_summary

EBNERD_DEMO_URL = "https://ebnerd-dataset.s3.eu-west-1.amazonaws.com/ebnerd_demo.zip"
DEFAULT_EBNERD_DIR = REPO_ROOT / "study" / "data" / "ebnerd"
DEFAULT_ZIP_PATH = DEFAULT_EBNERD_DIR / "ebnerd_demo.zip"
DEFAULT_RAW_DIR = DEFAULT_EBNERD_DIR / "raw"
DEFAULT_EVAL_SET_PATH = DEFAULT_EBNERD_DIR / "eval_set.json"
DEFAULT_MANIFEST_PATH = REPO_ROOT / "study" / "ebnerd_eval_manifest.json"

DEEP_READ_MIN_SEC = 30.0
DEEP_READ_MIN_SCROLL = 50.0
QUICK_BOUNCE_MAX_SEC = 10.0
MAX_NEED_TEXT_CHARS = 600


def _is_ignored_archive_path(path: Path) -> bool:
    return "__MACOSX" in path.parts or path.name.startswith("._")


def download_and_extract(
    url: str = EBNERD_DEMO_URL,
    zip_path: Path = DEFAULT_ZIP_PATH,
    raw_dir: Path = DEFAULT_RAW_DIR,
) -> Path:
    """Download ebnerd_demo.zip if absent and extract parquet files safely."""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if not (zip_path.exists() and zip_path.stat().st_size > 0):
        part_path = zip_path.with_suffix(".zip.part")
        if part_path.exists():
            part_path.unlink()
        print(f"Downloading {url} -> {zip_path} ...", flush=True)
        try:
            with httpx.stream("GET", url, follow_redirects=True, timeout=180.0) as resp:
                if resp.status_code != 200:
                    raise RuntimeError(f"Failed to download {url}: HTTP {resp.status_code}")
                with part_path.open("wb") as fh:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                        fh.write(chunk)
            part_path.replace(zip_path)
        except Exception as exc:
            if part_path.exists():
                part_path.unlink()
            raise RuntimeError(f"Download error for {url}: {exc}") from exc
    else:
        print(f"Using existing archive: {zip_path} ({zip_path.stat().st_size} bytes)", flush=True)

    raw_dir.mkdir(parents=True, exist_ok=True)
    existing_parquets = [
        p for p in raw_dir.rglob("*.parquet") if not _is_ignored_archive_path(p)
    ]
    if not existing_parquets:
        print(f"Extracting {zip_path} -> {raw_dir} ...", flush=True)
        raw_root = raw_dir.resolve()
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.infolist():
                target = (raw_root / member.filename).resolve()
                if not str(target).startswith(str(raw_root)):
                    raise RuntimeError(f"Unsafe zip member path rejected: {member.filename}")
            zf.extractall(raw_root)
    return raw_dir


def _find_articles_parquet(raw_dir: Path) -> Optional[Path]:
    matches = sorted(
        p for p in raw_dir.rglob("articles.parquet") if not _is_ignored_archive_path(p)
    )
    return matches[0] if matches else None


def _find_split_paths(raw_dir: Path, split_name: str) -> Optional[Tuple[Path, Path]]:
    for d in sorted(raw_dir.rglob(split_name)):
        if _is_ignored_archive_path(d) or not d.is_dir():
            continue
        beh = d / "behaviors.parquet"
        hist = d / "history.parquet"
        if beh.exists() and hist.exists():
            return beh, hist
    return None


def _describe_series(name: str, series: pd.Series) -> None:
    total = len(series)
    null_cnt = int(series.isna().sum())
    null_pct = (null_cnt / total * 100.0) if total else 0.0
    valid = pd.to_numeric(series.dropna(), errors="coerce").dropna()
    if len(valid) == 0:
        print(f"  {name}: count={total}, null={null_cnt} ({null_pct:.2f}%), non-null=0")
        return
    pcts = np.percentile(valid.to_numpy(dtype=float), [0, 25, 50, 75, 90, 100])
    print(
        f"  {name}: count={total}, null={null_cnt} ({null_pct:.2f}%), "
        f"min={pcts[0]:.2f}, p25={pcts[1]:.2f}, median={pcts[2]:.2f}, "
        f"p75={pcts[3]:.2f}, p90={pcts[4]:.2f}, max={pcts[5]:.2f}"
    )


def _list_len_series(series: pd.Series) -> pd.Series:
    return series.map(lambda v: float(len(v)) if v is not None and hasattr(v, "__len__") else np.nan)


def inspect_dataset(raw_dir: Path) -> None:
    """Print extracted files, table schemas, row counts, null rates, and quantiles."""
    all_files = sorted(
        p for p in raw_dir.rglob("*") if p.is_file() and not _is_ignored_archive_path(p)
    )
    print(f"\n=== Extracted files under {raw_dir} ({len(all_files)} files) ===")
    for fpath in all_files:
        rel = fpath.relative_to(raw_dir)
        print(f"  {rel} ({fpath.stat().st_size:,} bytes)")

    art_path = _find_articles_parquet(raw_dir)
    split_used = "validation"
    split_paths = _find_split_paths(raw_dir, "validation")
    if split_paths is None:
        split_used = "train"
        split_paths = _find_split_paths(raw_dir, "train")

    tables: List[Tuple[str, Optional[Path]]] = [
        ("articles", art_path),
        ("behaviors", split_paths[0] if split_paths else None),
        ("history", split_paths[1] if split_paths else None),
    ]
    for label, fpath in tables:
        if fpath is None or not fpath.exists():
            print(f"\n[MISSING] {label}.parquet not found under {raw_dir}")
            continue
        df = pd.read_parquet(fpath)
        rel = fpath.relative_to(raw_dir)
        print(f"\n=== {rel}: rows={len(df):,}, cols={len(df.columns)} ===")
        for col in df.columns:
            null_cnt = int(df[col].isna().sum())
            null_pct = (null_cnt / len(df) * 100.0) if len(df) else 0.0
            print(f"  - {col:<28} dtype={str(df[col].dtype):<20} nulls={null_cnt:,} ({null_pct:.2f}%)")

        if label == "behaviors":
            print(f"\n=== Behaviors Quantiles ({split_used}) ===")
            for num_col in ("next_read_time", "next_scroll_percentage"):
                if num_col in df.columns:
                    _describe_series(num_col, df[num_col])
            for list_col in ("article_ids_inview", "article_ids_clicked"):
                if list_col in df.columns:
                    _describe_series(f"len({list_col})", _list_len_series(df[list_col]))


def classify_engagement(next_read_time: float, next_scroll_percentage: float) -> str:
    """Classify clicked impression engagement into deep_read, quick_bounce, or moderate."""
    if (
        next_read_time >= DEEP_READ_MIN_SEC
        and next_scroll_percentage >= DEEP_READ_MIN_SCROLL
    ):
        return "deep_read"
    if next_read_time < QUICK_BOUNCE_MAX_SEC:
        return "quick_bounce"
    return "moderate"


def format_candidate_summary(
    subtitle: Any,
    body: Any,
    *,
    max_summary_chars: int = 350,
) -> str:
    """Use subtitle; append body start if subtitle is empty or < 60 chars; clean and truncate."""
    sub_clean = clean_text("" if subtitle is None or pd.isna(subtitle) else str(subtitle))
    body_clean = clean_text("" if body is None or pd.isna(body) else str(body))
    if len(sub_clean) < 60 and body_clean:
        combined = f"{sub_clean} {body_clean}".strip() if sub_clean else body_clean
    else:
        combined = sub_clean or body_clean
    if not combined:
        return ""
    return normalize_summary(combined, max_chars=max_summary_chars)


def truncate_need_text(
    interests: Sequence[str],
    history_titles: Sequence[str],
    *,
    max_chars: int = MAX_NEED_TEXT_CHARS,
) -> str:
    """Build compact user need_text truncated cleanly to <= max_chars."""
    cats = ", ".join(interests) if interests else "General"
    reads = " | ".join(history_titles) if history_titles else "None"
    full = f"Top categories: {cats}. Recent reads: {reads}"
    if len(full) <= max_chars:
        return full
    if max_chars <= 1:
        return full[:max_chars]
    cut_limit = max_chars - 1
    space_idx = full.rfind(" ", 0, cut_limit + 1)
    if space_idx > max(20, cut_limit // 2):
        prefix = full[:space_idx].rstrip(" |,.;:-")
    else:
        prefix = full[:cut_limit].rstrip(" |,.;:-")
    return f"{prefix}…"


def _to_iso_str(val: Any) -> Optional[str]:
    if val is None:
        return None
    if isinstance(val, pd.Timestamp):
        if pd.isna(val):
            return None
        return val.isoformat()
    if isinstance(val, datetime):
        return val.isoformat()
    try:
        if pd.isna(val):
            return None
    except TypeError:
        pass
    return str(val)


def _to_int_list(seq: Any) -> List[int]:
    if seq is None:
        return []
    if hasattr(seq, "tolist"):
        seq = seq.tolist()
    out: List[int] = []
    for item in seq:
        if item is None:
            continue
        out.append(int(item))
    return out


def _is_valid_finite_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    if math.isnan(num) or math.isinf(num):
        return None
    return num


def _build_article_lookup(
    articles_df: pd.DataFrame,
    *,
    max_summary_chars: int,
) -> Dict[int, Dict[str, Any]]:
    lookup: Dict[int, Dict[str, Any]] = {}
    has_subtitle = "subtitle" in articles_df.columns
    has_body = "body" in articles_df.columns
    has_cat = "category_str" in articles_df.columns
    has_pub = "published_time" in articles_df.columns

    for row in articles_df.itertuples(index=False):
        aid = int(row.article_id)
        raw_title = getattr(row, "title", None)
        title = clean_text("" if raw_title is None or pd.isna(raw_title) else str(raw_title))
        if not title:
            continue
        subtitle = getattr(row, "subtitle", None) if has_subtitle else ""
        body = getattr(row, "body", None) if has_body else ""
        summary = format_candidate_summary(subtitle, body, max_summary_chars=max_summary_chars)
        raw_cat = getattr(row, "category_str", "") if has_cat else ""
        cat = clean_text("" if raw_cat is None or pd.isna(raw_cat) else str(raw_cat)) or "Uncategorized"
        pub = _to_iso_str(getattr(row, "published_time", None)) if has_pub else None
        lookup[aid] = {
            "article_id": aid,
            "title": title,
            "summary": summary,
            "category": cat,
            "published_time": pub,
        }
    return lookup


def _build_user_history_lookup(
    history_df: pd.DataFrame,
    articles_by_id: Dict[int, Dict[str, Any]],
) -> Dict[int, List[int]]:
    """Map user_id -> list of valid historical article_ids sorted newest-first."""
    has_times = "impression_time_fixed" in history_df.columns
    user_history: Dict[int, List[int]] = {}
    for row in history_df.itertuples(index=False):
        uid = int(row.user_id)
        art_ids = _to_int_list(getattr(row, "article_id_fixed", None))
        if not art_ids:
            continue
        if has_times:
            raw_times = getattr(row, "impression_time_fixed", None)
            if raw_times is not None and hasattr(raw_times, "tolist"):
                raw_times = raw_times.tolist()
            if raw_times is not None and len(raw_times) == len(art_ids):
                paired = [
                    (
                        pd.Timestamp(t).value if not pd.isna(t) else 0,
                        idx,
                        int(aid),
                    )
                    for idx, (t, aid) in enumerate(zip(raw_times, art_ids))
                    if int(aid) in articles_by_id
                ]
                paired.sort(key=lambda x: (-x[0], -x[1]))
                valid_ids = [aid for _, _, aid in paired]
            else:
                valid_ids = [aid for aid in reversed(art_ids) if aid in articles_by_id]
        else:
            valid_ids = [aid for aid in reversed(art_ids) if aid in articles_by_id]
        if valid_ids:
            user_history[uid] = valid_ids
    return user_history


def _filter_split_impressions(
    split_name: str,
    behaviors_df: pd.DataFrame,
    user_history: Dict[int, List[int]],
    articles_by_id: Dict[int, Dict[str, Any]],
    *,
    min_candidates: int,
    max_candidates: int,
    min_history: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    drops = {
        "raw_impressions": len(behaviors_df),
        "dropped_min_history": 0,
        "dropped_candidate_bounds": 0,
        "dropped_missing_candidate_article": 0,
        "dropped_not_single_click": 0,
        "dropped_missing_engagement": 0,
        "eligible_impressions": 0,
    }
    eligible: List[Dict[str, Any]] = []

    for row in behaviors_df.itertuples(index=False):
        uid = int(row.user_id)
        hist_ids = user_history.get(uid)
        if not hist_ids or len(hist_ids) < min_history:
            drops["dropped_min_history"] += 1
            continue

        inview_ids = _to_int_list(getattr(row, "article_ids_inview", None))
        if len(inview_ids) < min_candidates or len(inview_ids) > max_candidates:
            drops["dropped_candidate_bounds"] += 1
            continue
        # Deduplicate while preserving deterministic order if any duplicates exist
        inview_unique = list(dict.fromkeys(inview_ids))
        if len(inview_unique) < min_candidates or len(inview_unique) > max_candidates:
            drops["dropped_candidate_bounds"] += 1
            continue
        if any(aid not in articles_by_id for aid in inview_unique):
            drops["dropped_missing_candidate_article"] += 1
            continue

        clicked_ids = _to_int_list(getattr(row, "article_ids_clicked", None))
        if len(clicked_ids) != 1 or clicked_ids[0] not in set(inview_unique):
            drops["dropped_not_single_click"] += 1
            continue

        read_time = _is_valid_finite_float(getattr(row, "next_read_time", None))
        scroll_pct = _is_valid_finite_float(getattr(row, "next_scroll_percentage", None))
        if read_time is None or scroll_pct is None:
            drops["dropped_missing_engagement"] += 1
            continue

        bucket = classify_engagement(read_time, scroll_pct)
        eligible.append(
            {
                "impression_id": int(row.impression_id),
                "user_id": uid,
                "impression_time": _to_iso_str(getattr(row, "impression_time", None)),
                "split": split_name,
                "inview_ids": sorted(inview_unique),
                "clicked_article_id": int(clicked_ids[0]),
                "next_read_time": round(read_time, 4),
                "next_scroll_percentage": round(scroll_pct, 4),
                "engagement_bucket": bucket,
                "hist_ids": hist_ids,
            }
        )

    drops["eligible_impressions"] = len(eligible)
    return eligible, drops


def _dedup_one_per_user(
    impressions: List[Dict[str, Any]],
    *,
    seed: int,
    exclude_user_ids: Optional[set[int]] = None,
) -> Tuple[List[Dict[str, Any]], int]:
    """Deterministically keep at most 1 eligible impression per user_id."""
    grouped: Dict[int, List[Dict[str, Any]]] = {}
    for imp in impressions:
        uid = imp["user_id"]
        if exclude_user_ids and uid in exclude_user_ids:
            continue
        grouped.setdefault(uid, []).append(imp)

    rng = random.Random(seed)
    deduped: List[Dict[str, Any]] = []
    for uid in sorted(grouped.keys()):
        choices = sorted(grouped[uid], key=lambda x: (x["split"], x["impression_id"]))
        deduped.append(rng.choice(choices))

    dropped_dup_users = sum(len(v) - 1 for v in grouped.values())
    return deduped, dropped_dup_users


def _stratified_sample(
    candidates: List[Dict[str, Any]],
    *,
    size: int,
    seed: int,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Sample target proportions 100:100:50 (40%:40%:20%) across deep_read/quick_bounce/moderate."""
    warnings: List[str] = []
    if not candidates or size <= 0:
        return [], warnings

    t_deep = round(size * 0.40)
    t_bounce = round(size * 0.40)
    t_mod = max(0, size - t_deep - t_bounce)
    targets = {"deep_read": t_deep, "quick_bounce": t_bounce, "moderate": t_mod}

    rng = random.Random(seed)
    buckets: Dict[str, List[Dict[str, Any]]] = {
        "deep_read": [],
        "quick_bounce": [],
        "moderate": [],
    }
    for imp in sorted(candidates, key=lambda x: (x["split"], x["impression_id"])):
        buckets[imp["engagement_bucket"]].append(imp)

    for b_list in buckets.values():
        rng.shuffle(b_list)

    selected: List[Dict[str, Any]] = []
    leftovers: List[Dict[str, Any]] = []
    for b_name in ("deep_read", "quick_bounce", "moderate"):
        avail = buckets[b_name]
        tgt = targets[b_name]
        take = min(tgt, len(avail))
        if len(avail) < tgt:
            warnings.append(
                f"Bucket '{b_name}' shortfall: wanted {tgt}, only {len(avail)} available."
            )
        selected.extend(avail[:take])
        leftovers.extend(avail[take:])

    remaining_needed = min(size, len(candidates)) - len(selected)
    if remaining_needed > 0 and leftovers:
        rng.shuffle(leftovers)
        selected.extend(leftovers[:remaining_needed])

    selected.sort(key=lambda x: (x["split"], x["impression_id"]))
    return selected, warnings


def _build_user_profile_record(
    hist_ids: List[int],
    articles_by_id: Dict[int, Dict[str, Any]],
    *,
    max_history_titles: int,
) -> Dict[str, Any]:
    cat_counts: Counter[str] = Counter()
    first_seen_order: Dict[str, int] = {}
    for idx, aid in enumerate(hist_ids):
        cat = articles_by_id[aid]["category"]
        cat_counts[cat] += 1
        first_seen_order.setdefault(cat, idx)

    top_categories = sorted(
        cat_counts.keys(),
        key=lambda c: (-cat_counts[c], first_seen_order[c], c),
    )[:3]

    history_titles: List[str] = []
    seen_titles: set[str] = set()
    for aid in hist_ids:
        title = articles_by_id[aid]["title"]
        if title in seen_titles:
            continue
        seen_titles.add(title)
        history_titles.append(title)
        if len(history_titles) >= max_history_titles:
            break

    need_text = truncate_need_text(top_categories, history_titles, max_chars=MAX_NEED_TEXT_CHARS)
    return {
        "interests": top_categories,
        "history_titles": history_titles,
        "need_text": need_text,
    }


def build_eval_set_from_frames(
    articles_df: pd.DataFrame,
    splits_data: Sequence[Tuple[str, pd.DataFrame, pd.DataFrame]],
    *,
    primary_split: str = "validation",
    size: int = 250,
    seed: int = 42,
    min_candidates: int = 5,
    max_candidates: int = 15,
    min_history: int = 5,
    max_history_titles: int = 8,
    max_summary_chars: int = 350,
    allow_train_fallback: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any], List[str]]:
    """Build eval_set payload and aggregate manifest from in-memory DataFrames."""
    articles_by_id = _build_article_lookup(articles_df, max_summary_chars=max_summary_chars)

    split_map = {name: (beh, hist) for name, beh, hist in splits_data}
    if primary_split not in split_map:
        raise ValueError(f"Primary split '{primary_split}' not found in dataset.")

    beh_primary, hist_primary = split_map[primary_split]
    user_hist_primary = _build_user_history_lookup(hist_primary, articles_by_id)
    elig_primary, drops_primary = _filter_split_impressions(
        primary_split,
        beh_primary,
        user_hist_primary,
        articles_by_id,
        min_candidates=min_candidates,
        max_candidates=max_candidates,
        min_history=min_history,
    )
    dedup_primary, dup_users_primary = _dedup_one_per_user(elig_primary, seed=seed)
    drops_primary["dropped_duplicate_user_impressions"] = dup_users_primary
    drops_primary["unique_user_eligible"] = len(dedup_primary)

    all_drop_counts: Dict[str, Dict[str, int]] = {primary_split: drops_primary}
    combined_eligible = list(dedup_primary)
    splits_used = [primary_split]

    if primary_split == "validation" and len(dedup_primary) < 200:
        print(
            f"[INFO] validation has {len(dedup_primary)} unique-user eligible impressions (< 200).",
            flush=True,
        )
        if allow_train_fallback and "train" in split_map:
            beh_train, hist_train = split_map["train"]
            user_hist_train = _build_user_history_lookup(hist_train, articles_by_id)
            elig_train, drops_train = _filter_split_impressions(
                "train",
                beh_train,
                user_hist_train,
                articles_by_id,
                min_candidates=min_candidates,
                max_candidates=max_candidates,
                min_history=min_history,
            )
            seen_users = {imp["user_id"] for imp in dedup_primary}
            dedup_train, dup_users_train = _dedup_one_per_user(
                elig_train, seed=seed, exclude_user_ids=seen_users
            )
            drops_train["dropped_duplicate_user_impressions"] = dup_users_train
            drops_train["unique_user_eligible_new_users"] = len(dedup_train)
            all_drop_counts["train"] = drops_train
            combined_eligible.extend(dedup_train)
            splits_used.append("train")

    sampled, warnings = _stratified_sample(combined_eligible, size=size, seed=seed)
    for warn in warnings:
        print(f"[WARNING] {warn}", flush=True)

    impressions_out: List[Dict[str, Any]] = []
    bucket_counts: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()
    cand_counts: List[int] = []
    category_counts: Counter[str] = Counter()

    for imp in sampled:
        profile_rec = _build_user_profile_record(
            imp["hist_ids"],
            articles_by_id,
            max_history_titles=max_history_titles,
        )
        clicked_aid = imp["clicked_article_id"]
        bucket = imp["engagement_bucket"]
        candidates_out: List[Dict[str, Any]] = []
        for aid in imp["inview_ids"]:
            art = articles_by_id[aid]
            is_clicked = aid == clicked_aid
            category_counts[art["category"]] += 1
            candidates_out.append(
                {
                    "article_id": aid,
                    "title": art["title"],
                    "summary": art["summary"],
                    "category": art["category"],
                    "published_time": art["published_time"],
                    "clicked": is_clicked,
                    "engagement_label": bucket if is_clicked else "not_clicked",
                }
            )

        bucket_counts[bucket] += 1
        split_counts[imp["split"]] += 1
        cand_counts.append(len(candidates_out))
        impressions_out.append(
            {
                "impression_id": imp["impression_id"],
                "user_id": imp["user_id"],
                "impression_time": imp["impression_time"],
                "split": imp["split"],
                "clicked_article_id": clicked_aid,
                "next_read_time": imp["next_read_time"],
                "next_scroll_percentage": imp["next_scroll_percentage"],
                "engagement_bucket": bucket,
                "user_profile": profile_rec,
                "candidates": candidates_out,
            }
        )

    thresholds = {
        "deep_read": {
            "next_read_time_gte": DEEP_READ_MIN_SEC,
            "next_scroll_percentage_gte": DEEP_READ_MIN_SCROLL,
        },
        "quick_bounce": {
            "next_read_time_lt": QUICK_BOUNCE_MAX_SEC,
        },
        "moderate": "all other eligible clicks",
    }
    bucket_summary = {
        "deep_read": bucket_counts.get("deep_read", 0),
        "quick_bounce": bucket_counts.get("quick_bounce", 0),
        "moderate": bucket_counts.get("moderate", 0),
    }

    eval_payload = {
        "dataset": "ebnerd_demo",
        "split": primary_split,
        "splits_used": dict(split_counts),
        "seed": seed,
        "total_impressions": len(impressions_out),
        "unique_users": len({imp["user_id"] for imp in impressions_out}),
        "bucket_counts": bucket_summary,
        "thresholds": thresholds,
        "impressions": impressions_out,
    }

    if cand_counts:
        cand_stats = {
            "min": int(min(cand_counts)),
            "median": float(np.median(cand_counts)),
            "max": int(max(cand_counts)),
        }
    else:
        cand_stats = {"min": 0, "median": 0.0, "max": 0}

    manifest_payload = {
        "dataset": "ebnerd_demo",
        "splits_used": dict(split_counts),
        "seed": seed,
        "total_impressions": len(impressions_out),
        "unique_users": eval_payload["unique_users"],
        "bucket_counts": bucket_summary,
        "candidate_count_stats": cand_stats,
        "top_categories": dict(category_counts.most_common(15)),
        "thresholds": thresholds,
        "drop_counts": all_drop_counts,
        "warnings": warnings,
    }
    return eval_payload, manifest_payload, warnings


def prepare_eval_set(
    *,
    raw_dir: Path = DEFAULT_RAW_DIR,
    eval_set_path: Path = DEFAULT_EVAL_SET_PATH,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    split: str = "validation",
    size: int = 250,
    seed: int = 42,
    min_candidates: int = 5,
    max_candidates: int = 15,
    min_history: int = 5,
    max_history_titles: int = 8,
    max_summary_chars: int = 350,
    allow_train_fallback: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Load parquet files from raw_dir and write eval_set.json + ebnerd_eval_manifest.json."""
    art_path = _find_articles_parquet(raw_dir)
    if art_path is None:
        raise FileNotFoundError(f"articles.parquet not found under {raw_dir}")
    articles_df = pd.read_parquet(art_path)

    splits_data: List[Tuple[str, pd.DataFrame, pd.DataFrame]] = []
    for sp in ("validation", "train"):
        sp_paths = _find_split_paths(raw_dir, sp)
        if sp_paths is not None:
            beh_df = pd.read_parquet(sp_paths[0])
            hist_df = pd.read_parquet(sp_paths[1])
            splits_data.append((sp, beh_df, hist_df))

    eval_payload, manifest_payload, _ = build_eval_set_from_frames(
        articles_df,
        splits_data,
        primary_split=split,
        size=size,
        seed=seed,
        min_candidates=min_candidates,
        max_candidates=max_candidates,
        min_history=min_history,
        max_history_titles=max_history_titles,
        max_summary_chars=max_summary_chars,
        allow_train_fallback=allow_train_fallback,
    )

    eval_set_path.parent.mkdir(parents=True, exist_ok=True)
    eval_bytes = json.dumps(eval_payload, indent=2, ensure_ascii=False).encode("utf-8")
    eval_set_path.write_bytes(eval_bytes)

    manifest_payload["eval_set_sha256"] = hashlib.sha256(eval_bytes).hexdigest()
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return eval_payload, manifest_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare and inspect EB-NeRD demo evaluation set.")
    parser.add_argument("--inspect", action="store_true", help="Inspect downloaded parquet files and exit.")
    parser.add_argument("--split", default="validation", choices=["validation", "train"])
    parser.add_argument("--size", type=int, default=250)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-candidates", type=int, default=5)
    parser.add_argument("--max-candidates", type=int, default=15)
    parser.add_argument("--min-history", type=int, default=5)
    parser.add_argument("--max-history-titles", type=int, default=8)
    parser.add_argument("--max-summary-chars", type=int, default=350)
    parser.add_argument("--allow-train-fallback", action="store_true")
    parser.add_argument("--zip-path", type=Path, default=DEFAULT_ZIP_PATH)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_EVAL_SET_PATH)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    args = parser.parse_args()

    raw_dir = download_and_extract(zip_path=args.zip_path, raw_dir=args.raw_dir)
    if args.inspect:
        inspect_dataset(raw_dir)
        return

    eval_payload, manifest = prepare_eval_set(
        raw_dir=raw_dir,
        eval_set_path=args.output,
        manifest_path=args.manifest,
        split=args.split,
        size=args.size,
        seed=args.seed,
        min_candidates=args.min_candidates,
        max_candidates=args.max_candidates,
        min_history=args.min_history,
        max_history_titles=args.max_history_titles,
        max_summary_chars=args.max_summary_chars,
        allow_train_fallback=args.allow_train_fallback,
    )
    print(f"\nWrote evaluation set: {args.output} ({args.output.stat().st_size:,} bytes)")
    print(f"Wrote manifest:       {args.manifest}")
    print(f"Splits used:          {manifest['splits_used']}")
    print(f"Total impressions:    {manifest['total_impressions']} (unique_users={manifest['unique_users']})")
    print(f"Bucket counts:        {manifest['bucket_counts']}")
    print(f"Candidate stats:      {manifest['candidate_count_stats']}")
    print(f"Drop counts:          {json.dumps(manifest['drop_counts'])}")

    if eval_payload["impressions"]:
        sample = eval_payload["impressions"][0]
        print(
            "\nSample impression (anonymized): "
            f"id={sample['impression_id']}, split={sample['split']}, "
            f"interests={sample['user_profile']['interests']}, "
            f"candidate_count={len(sample['candidates'])}, "
            f"engagement_bucket={sample['engagement_bucket']}"
        )


if __name__ == "__main__":
    main()
