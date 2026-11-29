import hashlib
from pathlib import Path
import random
from typing import List, Optional

from .base import ArticleView, RankedItem, Ranker, UserProfile, register_ranker
from .rules_ranker import load_rules_config


class RandomRanker(Ranker):
    name = "random"

    def __init__(self, config_path: Optional[Path] = None):
        cfg = load_rules_config(config_path=config_path)
        self.seed_salt = int(cfg["random_seed_salt"])

    def rank(self, profile: UserProfile, articles: List[ArticleView]) -> List[RankedItem]:
        if not articles:
            return []

        profile_text = "|".join(profile.interests) + "::" + (profile.need_text or "")
        seed_input = f"{profile_text}::{self.seed_salt}"
        seed_int = int.from_bytes(hashlib.sha256(seed_input.encode("utf-8")).digest()[:8], "big")
        rng = random.Random(seed_int)

        ordered_ids = sorted(art.id for art in articles)
        scored = [(art_id, rng.random()) for art_id in ordered_ids]
        scored.sort(key=lambda item: (-item[1], item[0]))

        return [
            RankedItem(article_id=art_id, score=score, rank=idx)
            for idx, (art_id, score) in enumerate(scored, start=1)
        ]


register_ranker("random", RandomRanker)
