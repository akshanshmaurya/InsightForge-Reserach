import re
from typing import Dict, Any, List, Optional, Callable
from collections import Counter
from .base_agent import BaseAgent

# Domain-tuned financial and technological sentiment lexicon
POSITIVE_TERMS = {
    "breakthrough": 0.85, "growth": 0.65, "record": 0.7, "soar": 0.8, "surge": 0.75,
    "outperform": 0.8, "profit": 0.6, "partnership": 0.5, "innovative": 0.6,
    "expansion": 0.55, "milestone": 0.7, "accelerate": 0.6, "efficiency": 0.5,
    "breakthroughs": 0.85, "bullish": 0.8, "adoption": 0.55, "secure": 0.5,
    "advancement": 0.65, "gain": 0.5, "rally": 0.75, "superior": 0.7, "revolution": 0.8
}

NEGATIVE_TERMS = {
    "plummet": -0.85, "decline": -0.6, "drop": -0.5, "crash": -0.9, "loss": -0.65,
    "lawsuit": -0.7, "breach": -0.8, "vulnerability": -0.75, "layoffs": -0.7,
    "investigation": -0.65, "antitrust": -0.7, "warning": -0.55, "risk": -0.5,
    "crisis": -0.85, "bearish": -0.8, "slump": -0.75, "halt": -0.6, "ban": -0.7,
    "fraud": -0.9, "collapse": -0.9, "struggle": -0.6, "failure": -0.8
}

class SentimentAgent(BaseAgent):
    def __init__(self):
        super().__init__(name="Sentiment & Trend Agent", role="NLP Sentiment & Market Dynamics")

    def _analyze_text_sentiment(self, text: str) -> Dict[str, Any]:
        tokens = re.findall(r'\b[a-z]{3,}\b', text.lower())
        pos_score = 0.0
        neg_score = 0.0
        pos_hits = []
        neg_hits = []

        for token in tokens:
            if token in POSITIVE_TERMS:
                pos_score += POSITIVE_TERMS[token]
                pos_hits.append(token)
            elif token in NEGATIVE_TERMS:
                neg_score += abs(NEGATIVE_TERMS[token])
                neg_hits.append(token)

        total_valence = pos_score + neg_score
        if total_valence == 0:
            compound = 0.0
        else:
            compound = (pos_score - neg_score) / (total_valence + 1.0)
            compound = max(-1.0, min(1.0, compound))

        compound = round(compound, 2)

        if compound >= 0.15:
            label = "Positive"
        elif compound <= -0.15:
            label = "Negative"
        else:
            label = "Neutral"

        return {
            "score": compound,
            "label": label,
            "pos_keywords": list(set(pos_hits))[:4],
            "neg_keywords": list(set(neg_hits))[:4]
        }

    async def run(self, state: Dict[str, Any], event_callback: Optional[Callable] = None) -> Dict[str, Any]:
        verified_articles = state.get("verified_articles", [])
        self.log(f"Executing NLP sentiment and trend analysis on {len(verified_articles)} validated articles...", callback=event_callback)

        positive_count = 0
        neutral_count = 0
        negative_count = 0
        total_score = 0.0
        entity_counter = Counter()
        trend_keywords_counter = Counter()

        for art in verified_articles:
            eval_text = f"{art.get('title', '')} {art.get('summary', '')} {' '.join(art.get('key_facts', []))}"
            sent_res = self._analyze_text_sentiment(eval_text)

            art["sentiment_label"] = sent_res["label"]
            art["sentiment_score"] = sent_res["score"]
            art["sentiment_signals"] = {
                "positive_indicators": sent_res["pos_keywords"],
                "negative_indicators": sent_res["neg_keywords"]
            }

            if sent_res["label"] == "Positive":
                positive_count += 1
            elif sent_res["label"] == "Negative":
                negative_count += 1
            else:
                neutral_count += 1

            total_score += sent_res["score"]

            for ent in art.get("entities", []):
                entity_counter[ent] += 1
            
            for t in art.get("tags", []):
                trend_keywords_counter[t] += 1

        n = len(verified_articles) or 1
        avg_sentiment = round(total_score / n, 2)

        # Determine Market Posture & Signal
        if avg_sentiment >= 0.25:
            market_signal = "Bullish Expansion"
            signal_color = "emerald"
        elif avg_sentiment <= -0.20:
            market_signal = "Bearish Correction"
            signal_color = "rose"
        elif positive_count > negative_count:
            market_signal = "Cautious Optimism"
            signal_color = "teal"
        else:
            market_signal = "Neutral / Stable"
            signal_color = "amber"

        top_entities = [ent for ent, _ in entity_counter.most_common(8)]
        top_trends = [tag for tag, _ in trend_keywords_counter.most_common(6)]

        sentiment_summary = {
            "average_score": avg_sentiment,
            "market_signal": market_signal,
            "signal_color": signal_color,
            "counts": {
                "positive": positive_count,
                "neutral": neutral_count,
                "negative": negative_count,
                "total": len(verified_articles)
            },
            "percentages": {
                "positive": round((positive_count / n) * 100, 1),
                "neutral": round((neutral_count / n) * 100, 1),
                "negative": round((negative_count / n) * 100, 1)
            },
            "top_entities": top_entities,
            "top_trends": top_trends
        }

        self.log(
            f"Sentiment modeling completed. Market Signal: '{market_signal}' (Avg Score: {avg_sentiment:+.2f}). "
            f"Pos: {positive_count}, Neu: {neutral_count}, Neg: {negative_count}.",
            level="SUCCESS",
            details=sentiment_summary,
            callback=event_callback
        )

        state["sentiment_summary"] = sentiment_summary
        return state
