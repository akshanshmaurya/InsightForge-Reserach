"""Offline cache-only exporter building self-contained demo/insightforge_demo.html."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Enforce offline HF mode before importing sentence-transformers / EmbeddingRanker.
os.environ["STUDY_OFFLINE_MODELS"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

BACKEND_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from scipy.stats import spearmanr
from sqlalchemy.orm import Session

from app.database import SessionLocal
from app.models.db_models import Article, StudyPool
from app.rankers.base import ArticleView, RankedItem, UserProfile, load_pool_articles
from app.rankers.embedding_ranker import DEFAULT_EMBEDDING_CACHE_DIR, EmbeddingRanker
from app.rankers.llm_client import resolve_study_llm_config
from app.rankers.llm_ranker import (
    DEFAULT_LLM_CACHE_DIR,
    EPOCH_UTC,
    LLMRanker,
    _cache_key,
    _fallback_article_hash,
    _profile_hash,
    _to_naive_utc,
)
from app.rankers.rules_ranker import RulesRanker
from app.study.text import build_participant_profile
from scripts.jury_demo_data import load_benchmark

DEFAULT_TEMPLATE_PATH = BACKEND_DIR / "app" / "static" / "demo" / "template.html"
DEFAULT_OUTPUT_PATH = REPO_ROOT / "demo" / "insightforge_demo.html"

DEMO_PROFILES: Tuple[Dict[str, Any], ...] = (
    {
        "key": "a",
        "label": "(a) Cybersecurity & Fintech",
        "interests": ["Cybersecurity", "Fintech & Banking"],
        "need_text": "I follow ransomware news and bank fraud for my security course",
    },
    {
        "key": "b",
        "label": "(b) Artificial Intelligence",
        "interests": ["Artificial Intelligence"],
        "need_text": "new language model releases and AI policy",
    },
    {
        "key": "c",
        "label": "(c) Healthcare & Biotech",
        "interests": ["Healthcare & Biotech"],
        "need_text": "drug discovery and clinical trial news",
    },
)


class CacheOnlyLLMClient:
    """Stub LLM client that strictly raises if any live API call is attempted."""

    def __init__(self, provider: str, model: str) -> None:
        self.provider = provider
        self.model = model

    async def complete(self, system: str, user: str) -> Any:
        raise RuntimeError(
            "Cache-only demo export attempted a live LLM API call, which is forbidden."
        )


def _jaccard_top10(items_a: List[RankedItem], items_b: List[RankedItem]) -> Optional[float]:
    top_a = {it.article_id for it in items_a[:10] if it.score is not None}
    top_b = {it.article_id for it in items_b[:10] if it.score is not None}
    if not top_a or not top_b:
        return None
    union = top_a | top_b
    return round(len(top_a & top_b) / len(union), 4) if union else None


def _spearman_llm_vs_embedding(
    llm_items: List[RankedItem],
    emb_items: List[RankedItem],
) -> Dict[str, Any]:
    llm_map = {it.article_id: float(it.score) for it in llm_items if it.score is not None}
    emb_map = {it.article_id: float(it.score) for it in emb_items if it.score is not None}
    common = [aid for aid in emb_map if aid in llm_map]
    if len(common) < 2:
        return {"n": len(common), "rho": None, "pvalue": None}
    res = spearmanr([llm_map[a] for a in common], [emb_map[a] for a in common])
    rho = float(res.statistic)
    pval = float(res.pvalue)
    if math.isnan(rho) or math.isnan(pval):
        return {"n": len(common), "rho": None, "pvalue": None}
    return {"n": len(common), "rho": round(rho, 4), "pvalue": pval}


def _reciprocal_rank_fusion(
    rankings: Dict[str, List[RankedItem]],
    *,
    k: int = 60,
) -> List[Dict[str, Any]]:
    """Compute demo_only Reciprocal Rank Fusion (k=60) over available scored rankers."""
    rank_maps: Dict[str, Dict[str, int]] = {}
    all_ids: Dict[str, None] = {}
    for rname, items in rankings.items():
        rmap: Dict[str, int] = {}
        for it in items:
            all_ids.setdefault(it.article_id, None)
            if it.score is not None:
                rmap[it.article_id] = it.rank
        rank_maps[rname] = rmap

    fused: List[Tuple[str, float, int, Dict[str, Optional[int]]]] = []
    for aid in all_ids:
        score = 0.0
        ranks: Dict[str, Optional[int]] = {}
        best_rank = 10**9
        for rname in ("rules", "embedding", "llm"):
            rk = rank_maps.get(rname, {}).get(aid)
            ranks[rname] = rk
            if rk is not None:
                score += 1.0 / (k + rk)
                if rk < best_rank:
                    best_rank = rk
        fused.append((aid, score, best_rank, ranks))

    fused.sort(key=lambda row: (-row[1], row[2], row[0]))
    return [
        {
            "article_id": aid,
            "rank": pos,
            "score": round(score, 6),
            "ranks": ranks,
        }
        for pos, (aid, score, _, ranks) in enumerate(fused, start=1)
    ]


def _read_llm_cache_only(
    profile: UserProfile,
    articles: List[ArticleView],
    *,
    provider: str,
    model: str,
    llm_cache_dir: Path,
) -> Tuple[List[RankedItem], Dict[str, Any], str, int]:
    """Load LLM scores strictly from study/cache/llm/ (trying v2 first, then v1)."""
    prof_hash = _profile_hash(profile)

    def _scan(prompt_version: str) -> Tuple[int, Dict[str, Dict[str, Any]]]:
        ranker = LLMRanker(
            client=CacheOnlyLLMClient(provider=provider, model=model),
            prompt_version=prompt_version,
            cache_dir=llm_cache_dir,
        )
        hits: Dict[str, Dict[str, Any]] = {}
        for art in articles:
            art_hash = art.content_hash or _fallback_article_hash(art)
            key = _cache_key(
                provider=provider,
                model=model,
                prompt_version=prompt_version,
                prof_hash=prof_hash,
                article_hash=art_hash,
            )
            cached = ranker._read_cache(key=key, prof_hash=prof_hash, art_hash=art_hash)
            if cached is not None:
                hits[art.id] = cached
        return len(hits), hits

    v2_count, v2_hits = _scan("need_judge_v2")
    if v2_count > 0:
        prompt_used = "need_judge_v2"
        hits_map = v2_hits
    else:
        v1_count, v1_hits = _scan("need_judge_v1")
        if v1_count > 0:
            prompt_used = "need_judge_v1"
            hits_map = v1_hits
        else:
            prompt_used = "need_judge_v2"
            hits_map = {}

    rows: List[Tuple[ArticleView, Optional[int]]] = []
    tokens_in = 0
    tokens_out = 0
    latencies: List[float] = []
    returned_models: List[str] = []

    for art in articles:
        payload = hits_map.get(art.id)
        if payload is not None:
            score: Optional[int] = int(payload["need_score"])
            tokens_in += int(payload.get("tokens_in") or 0)
            tokens_out += int(payload.get("tokens_out") or 0)
            if payload.get("latency_ms") is not None:
                latencies.append(float(payload["latency_ms"]))
            mr = payload.get("model_returned")
            if mr and str(mr) not in returned_models:
                returned_models.append(str(mr))
        else:
            score = None
        rows.append((art, score))

    rows.sort(
        key=lambda row: (
            row[1] is None,
            -(row[1] if row[1] is not None else 0),
            -((_to_naive_utc(row[0].published_date) or EPOCH_UTC) - EPOCH_UTC).total_seconds(),
            row[0].id,
        )
    )

    ranked = [
        RankedItem(
            article_id=art.id,
            score=float(sc) if sc is not None else None,
            rank=idx,
        )
        for idx, (art, sc) in enumerate(rows, start=1)
    ]

    mean_latency = round(sum(latencies) / len(latencies), 2) if latencies else None
    stats = {
        "latency_ms": mean_latency,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "provider": provider,
        "model_name": model,
        "model_returned": ", ".join(returned_models) if returned_models else None,
        "prompt_version": prompt_used,
        "distinct_scores": len({r.score for r in ranked if r.score is not None}),
    }
    return ranked, stats, prompt_used, len(hits_map)


def _load_article_urls(db: Session, snapshot_id: str) -> Dict[str, str]:
    rows = (
        db.query(Article.id, Article.url)
        .join(StudyPool, StudyPool.article_id == Article.id)
        .filter(StudyPool.snapshot_id == snapshot_id)
        .all()
    )
    return {aid: url for aid, url in rows}


def _safe_script_json(payload: Dict[str, Any]) -> str:
    raw = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    return (
        raw.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def build_demo_payload(
    *,
    db: Optional[Session] = None,
    snapshot_id: str = "pool_dev",
    embedding_cache_dir: Path = DEFAULT_EMBEDDING_CACHE_DIR,
    llm_cache_dir: Path = DEFAULT_LLM_CACHE_DIR,
    encoder: Any = None,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    profiles: Sequence[Dict[str, Any]] = DEMO_PROFILES,
) -> Dict[str, Any]:
    """Compute offline rankings + cache-only LLM results across the demo profiles."""
    if provider and model:
        resolved_provider, resolved_model = provider, model
    else:
        resolved_provider, resolved_model = resolve_study_llm_config(
            provider=provider,
            model=model,
        )

    owns_db = db is None
    session = db if db is not None else SessionLocal()
    try:
        articles = load_pool_articles(session, snapshot_id)
        urls_by_id = _load_article_urls(session, snapshot_id)
    finally:
        if owns_db:
            session.close()

    rules_ranker = RulesRanker()
    emb_ranker = EmbeddingRanker(encoder=encoder, cache_dir=embedding_cache_dir)

    articles_payload = {
        art.id: {
            "id": art.id,
            "title": art.title,
            "source": art.source,
            "industry": art.industry,
            "summary": art.summary,
            "url": urls_by_id.get(art.id, ""),
            "published_date": art.published_date.isoformat() if art.published_date else None,
        }
        for art in articles
    }

    profile_entries: List[Dict[str, Any]] = []
    for spec in profiles:
        profile = build_participant_profile(spec["interests"], spec["need_text"])

        rules_ranked = rules_ranker.rank(profile, articles)
        emb_ranked = emb_ranker.rank(profile, articles)
        llm_ranked, llm_stats, llm_prompt_used, llm_coverage = _read_llm_cache_only(
            profile,
            articles,
            provider=resolved_provider,
            model=resolved_model,
            llm_cache_dir=llm_cache_dir,
        )

        rankings_map = {
            "rules": rules_ranked,
            "embedding": emb_ranked,
            "llm": llm_ranked,
        }

        rank_keys = ("rules", "embedding", "llm")
        jaccard_matrix: Dict[str, Dict[str, Optional[float]]] = {}
        for rk_a in rank_keys:
            jaccard_matrix[rk_a] = {}
            for rk_b in rank_keys:
                jaccard_matrix[rk_a][rk_b] = (
                    1.0 if rk_a == rk_b else _jaccard_top10(rankings_map[rk_a], rankings_map[rk_b])
                )

        spearman_info = _spearman_llm_vs_embedding(llm_ranked, emb_ranked)
        combined_items = _reciprocal_rank_fusion(rankings_map, k=60)

        profile_entries.append(
            {
                "key": spec["key"],
                "label": spec["label"],
                "interests": list(profile.interests),
                "need_text": profile.need_text,
                "total_articles": len(articles),
                "llm_prompt_version_used": llm_prompt_used,
                "llm_coverage": llm_coverage,
                "ranker_stats": {
                    "rules": {
                        "latency_ms": None,
                        "tokens_in": 0,
                        "tokens_out": 0,
                        "model_name": f"rules_v{rules_ranker.config.get('version', 2)}",
                        "model_returned": None,
                        "prompt_version": None,
                    },
                    "embedding": {
                        "latency_ms": emb_ranker.last_stats.get("latency_ms"),
                        "tokens_in": 0,
                        "tokens_out": 0,
                        "model_name": emb_ranker.metadata.get("model_name"),
                        "model_returned": emb_ranker.metadata.get("model_revision"),
                        "prompt_version": None,
                    },
                    "llm": llm_stats,
                },
                "rankings": {
                    rname: [
                        {
                            "article_id": item.article_id,
                            "rank": item.rank,
                            "score": item.score,
                        }
                        for item in items
                    ]
                    for rname, items in rankings_map.items()
                },
                "combined": {
                    "demo_only": True,
                    "method": "reciprocal_rank_fusion",
                    "k": 60,
                    "note": "Demo feature only (RRF k=60); not part of the research study.",
                    "items": combined_items,
                },
                "agreement": {
                    "jaccard_top10": jaccard_matrix,
                    "spearman_llm_vs_embedding": spearman_info,
                },
            }
        )

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "snapshot_id": snapshot_id,
        "article_count": len(articles),
        "articles": articles_payload,
        "profiles": profile_entries,
    }


def export_demo_html(
    *,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    template_path: Path = DEFAULT_TEMPLATE_PATH,
    db: Optional[Session] = None,
    snapshot_id: str = "pool_dev",
    embedding_cache_dir: Path = DEFAULT_EMBEDDING_CACHE_DIR,
    llm_cache_dir: Path = DEFAULT_LLM_CACHE_DIR,
    encoder: Any = None,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    from_demo: Optional[Path] = None,
) -> Tuple[Path, Dict[str, Any]]:
    if from_demo is None:
        payload = build_demo_payload(
            db=db,
            snapshot_id=snapshot_id,
            embedding_cache_dir=embedding_cache_dir,
            llm_cache_dir=llm_cache_dir,
            encoder=encoder,
            provider=provider,
            model=model,
        )
    else:
        source = from_demo.read_text(encoding="utf-8")
        match = re.search(r'<script id="data" type="application/json">(.*?)</script>', source, re.DOTALL)
        if not match:
            raise ValueError(f"No exported ranking payload found in {from_demo}")
        payload = json.loads(match.group(1))
        if payload.get("snapshot_id") != snapshot_id:
            raise ValueError(f"The source export does not contain snapshot {snapshot_id!r}")
    template = template_path.read_text(encoding="utf-8")
    placeholder = '<script id="data" type="application/json">__DEMO_DATA_JSON__</script>'
    if placeholder not in template:
        raise ValueError(f"Template {template_path} is missing expected data script placeholder.")
    assets = {
        "__JURY_CSS__": "jury.css",
        "__JURY_JS__": "jury.js",
    }
    for marker, filename in assets.items():
        if marker in template:
            template = template.replace(marker, (template_path.parent / filename).read_text(encoding="utf-8"), 1)
    if "__JURY_BENCHMARK__" in template:
        template = template.replace("__JURY_BENCHMARK__", _safe_script_json(load_benchmark(REPO_ROOT / "study")), 1)
    injected = '<script id="data" type="application/json">' + _safe_script_json(payload) + "</script>"
    html_out = template.replace(placeholder, injected, 1)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html_out, encoding="utf-8")
    return output_path, payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Export self-contained offline demo HTML.")
    parser.add_argument("--snapshot-id", default="pool_dev", help="Snapshot ID in study_pool.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH, help="Output HTML path.")
    parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE_PATH, help="HTML template path.")
    parser.add_argument("--from-demo", type=Path, help="Reuse an existing export's rankings without inference.")
    args = parser.parse_args()

    out_path, payload = export_demo_html(
        output_path=args.output,
        template_path=args.template,
        snapshot_id=args.snapshot_id,
        from_demo=args.from_demo,
    )
    size_bytes = out_path.stat().st_size
    print(f"Exported demo HTML: {out_path} ({size_bytes} bytes)")
    for prof in payload["profiles"]:
        print(
            f"  Profile ({prof['key']}): LLM coverage {prof['llm_coverage']} of {prof['total_articles']} "
            f"| prompt={prof['llm_prompt_version_used']}"
        )


if __name__ == "__main__":
    main()
