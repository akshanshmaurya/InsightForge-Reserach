"""Run the 4-ranker EB-NeRD evaluation benchmark and write anonymized CSV outputs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence

BACKEND_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.ebnerd.rankers import (
    DEFAULT_OLLAMA_MODEL,
    MultilingualEmbeddingRanker,
    OllamaBatchLLMRanker,
    RandomEBNerdRanker,
    RulesEBNerdRanker,
)

DEFAULT_EVAL_SET_PATH = REPO_ROOT / "study" / "data" / "ebnerd" / "eval_set.json"
DEFAULT_OUT_DIR = REPO_ROOT / "study" / "results"

SCORES_COLUMNS = [
    "impression_id",
    "user_id",
    "engagement_bucket",
    "next_read_time",
    "next_scroll_percentage",
    "num_candidates",
    "article_id",
    "clicked",
    "engagement_label",
    "ranker",
    "score",
    "rank",
]

RUNS_COLUMNS = [
    "impression_id",
    "ranker",
    "latency_ms",
    "tokens_in",
    "tokens_out",
    "parse_failed",
    "missing_candidates",
    "distinct_scores",
    "cache_hit",
    "model_name",
    "prompt_version",
]


def _build_rankers(
    ranker_names: Sequence[str],
    *,
    llm_model: str,
    use_cache: bool,
    encoder: Any = None,
    llm_http_client: Any = None,
    embedding_cache_dir: Optional[Path] = None,
    llm_cache_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for name in ranker_names:
        key = name.strip().lower()
        if not key:
            continue
        if key == "rules":
            out[key] = RulesEBNerdRanker()
        elif key == "embedding":
            out[key] = MultilingualEmbeddingRanker(
                encoder=encoder,
                cache_dir=embedding_cache_dir,
                use_cache=use_cache,
            )
        elif key == "llm":
            out[key] = OllamaBatchLLMRanker(
                model=llm_model,
                cache_dir=llm_cache_dir,
                http_client=llm_http_client,
                use_cache=use_cache,
            )
        elif key == "random":
            out[key] = RandomEBNerdRanker()
        else:
            raise ValueError(f"Unknown EB-NeRD ranker '{name}'. Expected: rules, embedding, llm, random.")
    return out


def _compute_preview_metrics(
    score_rows: List[Dict[str, Any]],
    ranker_name: str,
) -> Dict[str, Dict[str, float]]:
    clicked_rows = [
        row for row in score_rows if row["ranker"] == ranker_name and row["clicked"]
    ]
    out: Dict[str, Dict[str, float]] = {}
    slices = {
        "all_clicks": clicked_rows,
        "deep_read": [r for r in clicked_rows if r["engagement_bucket"] == "deep_read"],
        "quick_bounce": [r for r in clicked_rows if r["engagement_bucket"] == "quick_bounce"],
    }
    for sname, rows in slices.items():
        if not rows:
            out[sname] = {"n": 0, "hit1": 0.0, "mrr": 0.0}
            continue
        hit1 = sum(1.0 for r in rows if int(r["rank"]) == 1) / len(rows)
        mrr = sum(1.0 / int(r["rank"]) for r in rows) / len(rows)
        out[sname] = {"n": len(rows), "hit1": round(hit1, 4), "mrr": round(mrr, 4)}
    return out


def run_evaluation(
    *,
    eval_set_path: Path = DEFAULT_EVAL_SET_PATH,
    out_dir: Path = DEFAULT_OUT_DIR,
    rankers: Sequence[str] = ("rules", "embedding", "llm", "random"),
    llm_model: str = DEFAULT_OLLAMA_MODEL,
    limit: Optional[int] = None,
    use_cache: bool = True,
    encoder: Any = None,
    llm_http_client: Any = None,
    embedding_cache_dir: Optional[Path] = None,
    llm_cache_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run requested rankers sequentially over eval_set.json and save CSV outputs."""
    payload = json.loads(eval_set_path.read_text(encoding="utf-8"))
    impressions: List[Dict[str, Any]] = list(payload.get("impressions") or [])
    if limit is not None and limit >= 0:
        impressions = impressions[:limit]

    ranker_objs = _build_rankers(
        rankers,
        llm_model=llm_model,
        use_cache=use_cache,
        encoder=encoder,
        llm_http_client=llm_http_client,
        embedding_cache_dir=embedding_cache_dir,
        llm_cache_dir=llm_cache_dir,
    )

    score_rows: List[Dict[str, Any]] = []
    run_rows: List[Dict[str, Any]] = []
    total_candidates_per_imp: Dict[int, int] = {}

    try:
        total_imps = len(impressions)
        for idx, imp in enumerate(impressions, start=1):
            imp_id = int(imp["impression_id"])
            uid = int(imp["user_id"])
            bucket = str(imp["engagement_bucket"])
            read_time = float(imp["next_read_time"])
            scroll_pct = float(imp["next_scroll_percentage"])
            profile = dict(imp["user_profile"])
            candidates = list(imp["candidates"])
            num_cands = len(candidates)
            total_candidates_per_imp[imp_id] = num_cands
            cand_meta = {int(c["article_id"]): c for c in candidates}

            for rname, ranker in ranker_objs.items():
                ranked_items, stats = ranker.rank(profile, candidates, imp_id)
                run_rows.append(
                    {
                        "impression_id": imp_id,
                        "ranker": rname,
                        "latency_ms": stats["latency_ms"],
                        "tokens_in": stats["tokens_in"],
                        "tokens_out": stats["tokens_out"],
                        "parse_failed": bool(stats["parse_failed"]),
                        "missing_candidates": int(stats["missing_candidates"]),
                        "distinct_scores": int(stats["distinct_scores"]),
                        "cache_hit": bool(stats["cache_hit"]),
                        "model_name": stats["model_name"],
                        "prompt_version": stats["prompt_version"] or "",
                    }
                )
                for item in ranked_items:
                    aid = int(item["article_id"])
                    cmeta = cand_meta[aid]
                    score_rows.append(
                        {
                            "impression_id": imp_id,
                            "user_id": uid,
                            "engagement_bucket": bucket,
                            "next_read_time": read_time,
                            "next_scroll_percentage": scroll_pct,
                            "num_candidates": num_cands,
                            "article_id": aid,
                            "clicked": bool(cmeta["clicked"]),
                            "engagement_label": str(cmeta["engagement_label"]),
                            "ranker": rname,
                            "score": item["score"] if item["score"] is not None else "",
                            "rank": int(item["rank"]),
                        }
                    )

            if idx % 25 == 0 or idx == total_imps:
                print(f"[{idx}/{total_imps}] impressions evaluated", flush=True)
    finally:
        for obj in ranker_objs.values():
            close_fn = getattr(obj, "close", None)
            if callable(close_fn):
                close_fn()

    out_dir.mkdir(parents=True, exist_ok=True)
    scores_path = out_dir / "ebnerd_scores.csv"
    runs_path = out_dir / "ebnerd_runs.csv"

    with scores_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=SCORES_COLUMNS)
        writer.writeheader()
        writer.writerows(score_rows)

    with runs_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=RUNS_COLUMNS)
        writer.writeheader()
        writer.writerows(run_rows)

    total_slots = sum(total_candidates_per_imp.values()) or 1
    summary: Dict[str, Any] = {}
    print("\n=== EB-NeRD Evaluation Summary ===")
    print(
        f"{'Ranker':<10} {'N':>4} {'MeanMs':>9} {'TokIn':>8} {'TokOut':>8} "
        f"{'ParseFail':>10} {'MissRate':>9} {'All H@1/MRR':>15} {'Deep H@1/MRR':>15} {'Bounce H@1/MRR':>15}"
    )
    print("-" * 114)
    for rname in ranker_objs:
        r_runs = [r for r in run_rows if r["ranker"] == rname]
        n_done = len(r_runs)
        mean_ms = round(sum(float(r["latency_ms"]) for r in r_runs) / max(1, n_done), 2)
        tot_in = sum(int(r["tokens_in"]) for r in r_runs)
        tot_out = sum(int(r["tokens_out"]) for r in r_runs)
        parse_rate = sum(1 for r in r_runs if r["parse_failed"]) / max(1, n_done)
        miss_rate = sum(int(r["missing_candidates"]) for r in r_runs) / total_slots
        preview = _compute_preview_metrics(score_rows, rname)

        summary[rname] = {
            "impressions": n_done,
            "mean_latency_ms": mean_ms,
            "tokens_in": tot_in,
            "tokens_out": tot_out,
            "parse_failure_rate": round(parse_rate, 4),
            "missing_candidate_rate": round(miss_rate, 4),
            "distinct_scores_list": [int(r["distinct_scores"]) for r in r_runs],
            "preview": preview,
        }
        all_s = f"{preview['all_clicks']['hit1']:.3f}/{preview['all_clicks']['mrr']:.3f}"
        deep_s = f"{preview['deep_read']['hit1']:.3f}/{preview['deep_read']['mrr']:.3f}"
        bnc_s = f"{preview['quick_bounce']['hit1']:.3f}/{preview['quick_bounce']['mrr']:.3f}"
        print(
            f"{rname:<10} {n_done:>4} {mean_ms:>9.2f} {tot_in:>8} {tot_out:>8} "
            f"{parse_rate:>9.2%} {miss_rate:>8.2%} {all_s:>15} {deep_s:>15} {bnc_s:>15}"
        )

    return {
        "scores_path": str(scores_path),
        "runs_path": str(runs_path),
        "summary": summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 4-ranker evaluation on EB-NeRD eval_set.json.")
    parser.add_argument("--eval-set", type=Path, default=DEFAULT_EVAL_SET_PATH)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--rankers", default="rules,embedding,llm,random")
    parser.add_argument("--model", default=DEFAULT_OLLAMA_MODEL)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    ranker_list = [r.strip() for r in args.rankers.split(",") if r.strip()]
    run_evaluation(
        eval_set_path=args.eval_set,
        out_dir=args.out_dir,
        rankers=ranker_list,
        llm_model=args.model,
        limit=args.limit,
        use_cache=args.resume,
    )


if __name__ == "__main__":
    main()

