from collections import Counter
from datetime import datetime, timezone
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Set
import yaml

from .base import ArticleView, RankedItem, Ranker, UserProfile, register_ranker

DEFAULT_RULES_CONFIG_PATH = Path(__file__).with_name("rules_config.yaml")
EPOCH_UTC = datetime(1970, 1, 1)

SHORT_TOKEN_ALLOWLIST: Set[str] = {
    "ai", "ml", "ev", "vc", "pc", "it", "5g", "ar", "vr", "qc",
}

STOPWORDS: Set[str] = {
    "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "you", "your", "our", "their", "they",
    "them", "its", "into", "over", "about", "after", "before", "will", "would",
    "could", "should", "can", "may", "might", "more", "most", "new", "all",
    "any", "each", "than", "then", "also", "how", "what", "when", "where",
    "which", "who", "why", "been", "being", "such", "some", "out", "use",
    "used", "using", "now", "one", "two",
}


def load_rules_config(config_path: Optional[Path] = None) -> Dict[str, Any]:
    path = config_path or DEFAULT_RULES_CONFIG_PATH
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}

    config: Dict[str, Any] = {
        "version": int(data.get("version", 2)),
        "w_relevance": float(data["w_relevance"]),
        "w_cred": float(data["w_cred"]),
        "w_recency": float(data["w_recency"]),
        "w_industry": float(data["w_industry"]),
        "w_bm25": float(data["w_bm25"]),
        "bm25_k1": float(data.get("bm25_k1", 1.5)),
        "bm25_b": float(data.get("bm25_b", 0.75)),
        "random_seed_salt": int(data.get("random_seed_salt", 20261130)),
    }

    top_sum = config["w_relevance"] + config["w_cred"] + config["w_recency"]
    if abs(top_sum - 1.0) > 1e-6:
        raise ValueError(f"Top-level rules weights must sum to 1.0, got {top_sum}")

    rel_sum = config["w_industry"] + config["w_bm25"]
    if abs(rel_sum - 1.0) > 1e-6:
        raise ValueError(f"Relevance sub-weights must sum to 1.0, got {rel_sum}")

    return config


def load_rules_weights(config_path: Optional[Path] = None) -> Dict[str, Any]:
    return load_rules_config(config_path=config_path)


def tokenize(text: str) -> List[str]:
    """Lowercase, split on non-alphanumerics, drop stopwords and non-allowlisted <3-char tokens."""
    if not text:
        return []
    parts = re.split(r"[^a-z0-9]+", text.lower())
    return [
        tok
        for tok in parts
        if tok and tok not in STOPWORDS and (len(tok) >= 3 or tok in SHORT_TOKEN_ALLOWLIST)
    ]


def _to_naive_utc(dt: Optional[datetime]) -> Optional[datetime]:
    if dt is None:
        return None
    if dt.tzinfo is not None:
        return dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


def compute_bm25_scores(
    query_tokens: List[str],
    docs_tokens: List[List[str]],
    k1: float = 1.5,
    b: float = 0.75,
) -> List[float]:
    """Pure-Python BM25 over tokenized documents, returning min-max normalized scores in [0, 1]."""
    n_docs = len(docs_tokens)
    if n_docs == 0 or not query_tokens:
        return [0.0] * n_docs

    unique_query = list(dict.fromkeys(query_tokens))
    doc_freqs: Counter = Counter()
    doc_term_counts: List[Counter] = []
    for doc in docs_tokens:
        tc = Counter(doc)
        doc_term_counts.append(tc)
        for term in unique_query:
            if tc.get(term, 0) > 0:
                doc_freqs[term] += 1

    avgdl = sum(len(doc) for doc in docs_tokens) / max(1, n_docs)
    if avgdl <= 0.0:
        return [0.0] * n_docs

    idfs: Dict[str, float] = {}
    for term in unique_query:
        df = doc_freqs.get(term, 0)
        if df > 0:
            idfs[term] = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
        else:
            idfs[term] = 0.0

    raw_scores: List[float] = []
    for idx, doc in enumerate(docs_tokens):
        dl = len(doc)
        if dl == 0:
            raw_scores.append(0.0)
            continue
        tc = doc_term_counts[idx]
        score = 0.0
        for term in unique_query:
            tf = tc.get(term, 0)
            if tf <= 0 or idfs[term] <= 0.0:
                continue
            denom = tf + k1 * (1.0 - b + b * (dl / avgdl))
            score += idfs[term] * ((tf * (k1 + 1.0)) / denom)
        raw_scores.append(score)

    max_score = max(raw_scores)
    min_score = min(raw_scores)
    if max_score <= 0.0:
        return [0.0] * n_docs
    if math.isclose(max_score, min_score):
        return [1.0] * n_docs
    span = max_score - min_score
    return [(s - min_score) / span for s in raw_scores]


class RulesRanker(Ranker):
    name = "rules"

    def __init__(self, config_path: Optional[Path] = None):
        self.config = load_rules_config(config_path=config_path)
        self.weights = self.config

    def rank(self, profile: UserProfile, articles: List[ArticleView]) -> List[RankedItem]:
        if not articles:
            return []

        w_rel = self.config["w_relevance"]
        w_cred = self.config["w_cred"]
        w_recency = self.config["w_recency"]
        w_industry = self.config["w_industry"]
        w_bm25 = self.config["w_bm25"]
        k1 = self.config["bm25_k1"]
        b = self.config["bm25_b"]

        profile_text = " ".join(profile.interests) + " " + (profile.need_text or "")
        query_tokens = tokenize(profile_text)
        interest_set = {i.strip().lower() for i in profile.interests if i and i.strip()}

        docs_tokens = [
            tokenize(" ".join([art.title, art.summary, " ".join(art.tags)]))
            for art in articles
        ]
        bm25_norm_scores = compute_bm25_scores(query_tokens, docs_tokens, k1=k1, b=b)

        dated_values = [
            dt for art in articles if (dt := _to_naive_utc(art.published_date)) is not None
        ]
        newest_dt = max(dated_values) if dated_values else None

        scored = []
        for idx, art in enumerate(articles):
            industry_match = 1.0 if art.industry.strip().lower() in interest_set else 0.0
            relevance = w_industry * industry_match + w_bm25 * bm25_norm_scores[idx]
            credibility = min(1.0, max(0.0, float(art.credibility_score)))

            art_dt = _to_naive_utc(art.published_date)
            if art_dt is None or newest_dt is None:
                recency = 0.0
                tie_ts = float("-inf")
            else:
                age_days = max(0.0, (newest_dt - art_dt).total_seconds() / 86400.0)
                recency = max(0.0, 1.0 - age_days / 7.0)
                tie_ts = (art_dt - EPOCH_UTC).total_seconds()

            score = w_rel * relevance + w_cred * credibility + w_recency * recency
            scored.append((art.id, float(score), tie_ts))

        scored.sort(key=lambda item: (-item[1], -item[2], item[0]))

        return [
            RankedItem(article_id=art_id, score=score, rank=idx)
            for idx, (art_id, score, _) in enumerate(scored, start=1)
        ]


register_ranker("rules", RulesRanker)
