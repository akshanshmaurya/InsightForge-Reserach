from datetime import datetime, timezone
from pathlib import Path
import re
from typing import Dict, List, Optional, Set
import yaml

from .base import ArticleView, RankedItem, Ranker, UserProfile, register_ranker

DEFAULT_RULES_CONFIG_PATH = Path(__file__).with_name("rules_config.yaml")
EPOCH_UTC = datetime(1970, 1, 1)

STOPWORDS: Set[str] = {
    "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "you", "your", "our", "their", "they",
    "them", "its", "into", "over", "about", "after", "before", "will", "would",
    "could", "should", "can", "may", "might", "more", "most", "new", "all",
    "any", "each", "than", "then", "also", "how", "what", "when", "where",
    "which", "who", "why", "been", "being", "such", "some", "out", "use",
    "used", "using", "now", "one", "two",
}


def load_rules_weights(config_path: Optional[Path] = None) -> Dict[str, float]:
    path = config_path or DEFAULT_RULES_CONFIG_PATH
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}

    weights = {
        "w_interest": float(data["w_interest"]),
        "w_cred": float(data["w_cred"]),
        "w_recency": float(data["w_recency"]),
    }
    total = sum(weights.values())
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Rules ranker weights must sum to 1.0, got {total}")
    return weights


def tokenize(text: str) -> List[str]:
    """Lowercase, split on non-alphanumerics, drop stopwords and tokens shorter than 3 chars."""
    if not text:
        return []
    parts = re.split(r"[^a-z0-9]+", text.lower())
    return [tok for tok in parts if len(tok) >= 3 and tok not in STOPWORDS]


def _to_naive_utc(dt: Optional[datetime]) -> Optional[datetime]:
    if dt is None:
        return None
    if dt.tzinfo is not None:
        return dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


class RulesRanker(Ranker):
    name = "rules"

    def __init__(self, config_path: Optional[Path] = None):
        self.weights = load_rules_weights(config_path=config_path)

    def rank(self, profile: UserProfile, articles: List[ArticleView]) -> List[RankedItem]:
        if not articles:
            return []

        w_interest = self.weights["w_interest"]
        w_cred = self.weights["w_cred"]
        w_recency = self.weights["w_recency"]

        profile_text = " ".join(profile.interests) + " " + (profile.need_text or "")
        profile_tokens = set(tokenize(profile_text))
        interest_set = {i.strip().lower() for i in profile.interests if i and i.strip()}

        dated_values = [
            dt for art in articles if (dt := _to_naive_utc(art.published_date)) is not None
        ]
        newest_dt = max(dated_values) if dated_values else None

        scored = []
        for art in articles:
            art_text = " ".join([art.title, art.summary, " ".join(art.tags), art.industry])
            art_tokens = set(tokenize(art_text))

            industry_match = 1.0 if art.industry.strip().lower() in interest_set else 0.0
            token_overlap = len(profile_tokens & art_tokens) / max(1, len(profile_tokens))
            interest_match = min(1.0, 0.5 * industry_match + 0.5 * token_overlap)

            credibility = min(1.0, max(0.0, float(art.credibility_score)))

            art_dt = _to_naive_utc(art.published_date)
            if art_dt is None or newest_dt is None:
                recency = 0.0
                tie_ts = float("-inf")
            else:
                age_days = max(0.0, (newest_dt - art_dt).total_seconds() / 86400.0)
                recency = max(0.0, 1.0 - age_days / 7.0)
                tie_ts = (art_dt - EPOCH_UTC).total_seconds()

            score = w_interest * interest_match + w_cred * credibility + w_recency * recency
            scored.append((art.id, float(score), tie_ts))

        scored.sort(key=lambda item: (-item[1], -item[2], item[0]))

        return [
            RankedItem(article_id=art_id, score=score, rank=idx)
            for idx, (art_id, score, _) in enumerate(scored, start=1)
        ]


register_ranker("rules", RulesRanker)
