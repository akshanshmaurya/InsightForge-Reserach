import re
from typing import Dict, Any, List, Optional, Callable
from .base_agent import BaseAgent

PROMOTIONAL_TRIGGERS = [
    r"\bbuy now\b", r"\bsponsored\b", r"\bdiscount code\b", r"\bpromoted\b",
    r"\blimited offer\b", r"\baffiliate link\b", r"\bgiveaway\b", r"\bclick here to claim\b",
    r"\bblack friday\b", r"\bcyber monday\b", r"\b\d+%\s*off\b", r"%\s*discount\b",
    r"\bcoupon\b", r"\bpromo code\b", r"\bdeal alert\b", r"\bsave up to\b",
]

CLICKBAIT_PATTERNS = [
    r"you won't believe", r"shocking truth", r"this one trick", r"mind blowing",
    r"will blow your mind", r"doctors hate him", r"secret revealed"
]

HIGH_CREDIBILITY_SOURCES = [
    "reuters", "bloomberg", "techcrunch", "venturebeat", "wsj", "financial times",
    "nature", "mit technology review", "wired", "forbes", "hacker news", "arxiv",
    "fiercebiotech", "finextra", "electrek", "cleantechnica", "the hacker news"
]

class VerifierAgent(BaseAgent):
    def __init__(self):
        super().__init__(name="Verification Agent", role="Content Filtering & Fact Verification")

    def _is_promotional(self, text: str) -> bool:
        low = text.lower()
        return any(re.search(pat, low) for pat in PROMOTIONAL_TRIGGERS)

    def _calculate_credibility(self, source: str, title: str, text: str) -> float:
        score = 0.80
        source_lower = source.lower()

        # Source domain reputation
        if any(hcs in source_lower for hcs in HIGH_CREDIBILITY_SOURCES):
            score += 0.15
        
        # Penalize clickbait patterns
        for cb in CLICKBAIT_PATTERNS:
            if re.search(cb, title.lower()):
                score -= 0.25

        # Penalize excessive uppercase in title
        if sum(1 for c in title if c.isupper()) / max(len(title), 1) > 0.45:
            score -= 0.10

        # Reward presence of factual data indicators (percentages, numbers, currencies)
        if re.search(r'\b\d+(\.\d+)?%|\$\d+(\.\d+)?[BMK]?\b', text):
            score += 0.05

        return round(max(0.2, min(0.99, score)), 2)

    def _extract_facts_and_entities(self, title: str, text: str) -> Dict[str, Any]:
        combined = f"{title}. {text}"
        
        # Extract numerical metrics and statistics
        stats = re.findall(r'(\d+(?:\.\d+)?%\s*(?:increase|decrease|growth|drop|reduction|surge|adoption)?|\$\d+(?:\.\d+)?\s*(?:billion|million|trillion|B|M|k)?)', combined, re.IGNORECASE)
        
        # Extract prominent capitalized tech/enterprise entities
        words = re.findall(r'\b[A-Z][a-zA-Z0-9_\-\.]{2,}\b', combined)
        common_words = {"The", "This", "That", "Next", "With", "From", "Leading", "Global", "New", "Market", "These", "Their", "According", "When", "What"}
        entities = list(dict.fromkeys([w for w in words if w not in common_words]))[:6]

        # Extract factual sentences
        sentences = [s.strip() for s in re.split(r'[\.\?\!]', text) if len(s.strip()) > 30]
        facts = sentences[:3] if sentences else [title]

        # Topic tags
        tags = []
        low = combined.lower()
        keywords_map = {
            "AI": ["ai", "llm", "neural", "deep learning", "agent"],
            "Biotech": ["genomics", "clinical", "fda", "biotech", "drug"],
            "Fintech": ["banking", "payment", "crypto", "defi", "capital"],
            "CleanTech": ["battery", "ev", "solar", "wind", "renewable"],
            "Security": ["malware", "vulnerability", "zero-day", "ransomware", "firewall"],
            "Enterprise": ["saas", "cloud", "datacenter", "architecture", "microservice"]
        }
        for tag, kws in keywords_map.items():
            if any(k in low for k in kws):
                tags.append(tag)

        return {
            "facts": facts,
            "entities": entities,
            "stats": stats[:4],
            "tags": tags or ["Industry Intelligence"]
        }

    def filter_verified(self, articles: List[Dict[str, Any]], verified_only: bool = True) -> List[Dict[str, Any]]:
        """Return only articles with is_verified == True when verified_only is enabled."""
        if not verified_only:
            return list(articles)
        return [art for art in articles if art.get("is_verified") is True]

    async def run(
        self,
        state: Dict[str, Any],
        event_callback: Optional[Callable] = None,
        verified_only: Optional[bool] = None,
    ) -> Dict[str, Any]:
        raw_articles = state.get("collected_articles", [])
        if verified_only is not None:
            filter_flag = bool(verified_only)
        elif state.get("verified_only") is not None:
            filter_flag = bool(state.get("verified_only"))
        else:
            filter_flag = True

        self.log(f"Beginning fact checking and noise filtration on {len(raw_articles)} ingested articles...", callback=event_callback)

        assessed_articles = []
        rejected_count = 0

        for art in raw_articles:
            title = art.get("title", "")
            raw_text = f"{art.get('summary', '')} {art.get('raw_content', '')}"

            # Step 1: Detect promotional or spam noise
            if self._is_promotional(title) or self._is_promotional(raw_text):
                rejected_count += 1
                self.log(f"Filtered out promotional sponsor content: '{title[:45]}...'", level="DEBUG", callback=event_callback)
                continue

            # Step 2: Source Credibility Evaluation
            cred_score = self._calculate_credibility(art.get("source", ""), title, raw_text)

            # Step 3: Fact & Entity Extraction
            extractions = self._extract_facts_and_entities(title, raw_text)

            art["credibility_score"] = cred_score
            art["is_verified"] = cred_score >= 0.65
            art["key_facts"] = extractions["facts"]
            art["entities"] = extractions["entities"]
            art["tags"] = extractions["tags"]
            art["key_stats"] = extractions["stats"]

            assessed_articles.append(art)

        verified_articles = self.filter_verified(assessed_articles, verified_only=filter_flag)
        unverified_dropped = len(assessed_articles) - len(verified_articles)

        self.log(
            f"Verification Complete. Retained {len(verified_articles)} factual reports "
            f"(Filtered {rejected_count} promotional, {unverified_dropped} unverified).",
            level="SUCCESS",
            details={
                "retained": len(verified_articles),
                "assessed": len(assessed_articles),
                "filtered_promotional": rejected_count,
                "filtered_unverified": unverified_dropped,
                "verified_only": filter_flag,
            },
            callback=event_callback
        )

        state["assessed_articles"] = assessed_articles
        state["verified_articles"] = verified_articles
        return state
