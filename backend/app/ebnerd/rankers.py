"""Four ranker families adapted for the EB-NeRD single-click evaluation benchmark."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
from urllib.parse import urlparse
import uuid

import httpx

from ..rankers.rules_ranker import compute_bm25_scores

BACKEND_DIR = Path(__file__).resolve().parent.parent.parent
REPO_ROOT = BACKEND_DIR.parent

DEFAULT_EBNERD_EMBEDDING_CACHE_DIR = REPO_ROOT / "study" / "cache" / "ebnerd_embeddings"
DEFAULT_EBNERD_LLM_CACHE_DIR = REPO_ROOT / "study" / "cache" / "ebnerd_llm"
PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"

MULTILINGUAL_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "qwen3:4b"
DEFAULT_BATCH_PROMPT_VERSION = "ebnerd_batch_v1"

EPOCH_UTC = datetime(1970, 1, 1)

# Fixed weights chosen before EB-NeRD evaluation; do not tune on eval_set.json.
RULES_W_RELEVANCE = 0.80
RULES_W_RECENCY = 0.20
RULES_W_CATEGORY = 0.40
RULES_W_BM25 = 0.60
RULES_BM25_K1 = 1.5
RULES_BM25_B = 0.75

DANISH_STOPWORDS: Set[str] = {
    "og", "i", "at", "det", "en", "et", "til", "er", "på", "for",
    "med", "af", "den", "de", "som", "har", "fra", "om", "vi", "du",
    "der", "var", "kan", "men", "ikke",
}

_TOKEN_RE = re.compile(r"[a-zæøå0-9]+")
_UNTRUSTED_TAG_RE = re.compile(r"</?(person|candidates)>", re.IGNORECASE)
_PLACEHOLDER_RE = re.compile(r"\{(interests|history_titles|candidates_block)\}")
_CODE_FENCE_START_RE = re.compile(r"^\s*```[a-zA-Z0-9_-]*\s*")
_CODE_FENCE_END_RE = re.compile(r"\s*```\s*$")


def tokenize_danish(text: str) -> List[str]:
    """Unicode-aware Danish tokenizer preserving æ/ø/å and tokens of length >= 2."""
    if not text:
        return []
    return [
        tok
        for tok in _TOKEN_RE.findall(text.lower())
        if len(tok) >= 2 and tok not in DANISH_STOPWORDS
    ]


def _parse_iso_datetime(value: Any) -> Optional[datetime]:
    if not value or not isinstance(value, str):
        return None
    raw = value.strip()
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if dt.tzinfo is not None:
            dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
        return dt
    except ValueError:
        return None


def _sort_and_rank(
    scored_rows: List[Tuple[Dict[str, Any], Optional[float]]],
) -> List[Dict[str, Any]]:
    """Sort deterministically by score desc (None last), published_time desc, article_id asc."""
    def _key(pair: Tuple[Dict[str, Any], Optional[float]]) -> Tuple[bool, float, float, int]:
        cand, score = pair
        dt = _parse_iso_datetime(cand.get("published_time"))
        tie_ts = (dt - EPOCH_UTC).total_seconds() if dt is not None else float("-inf")
        return (
            score is None,
            -(score if score is not None else 0.0),
            -tie_ts,
            int(cand["article_id"]),
        )

    ordered = sorted(scored_rows, key=_key)
    return [
        {
            "article_id": int(cand["article_id"]),
            "score": float(score) if score is not None else None,
            "rank": rank_idx,
        }
        for rank_idx, (cand, score) in enumerate(ordered, start=1)
    ]


def _sanitize_prompt_field(text: Any) -> str:
    s = "" if text is None else str(text)
    return _UNTRUSTED_TAG_RE.sub(lambda m: f"[{m.group(0)[1:-1]}]", s)


def _use_env_proxy(base_url: str) -> bool:
    host = (urlparse(base_url).hostname or "").lower()
    return host not in {"localhost", "127.0.0.1", "::1"}


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


class _OllamaPredictionError(RuntimeError):
    """Raised on Ollama HTTP 500 generation failures (e.g., token repeat abort)."""

    def __init__(self, message: str, latency_ms: float) -> None:
        super().__init__(message)
        self.latency_ms = latency_ms


class RulesEBNerdRanker:
    """Danish-safe Rules/BM25 ranker for EB-NeRD (fixed pre-evaluation weights)."""

    name = "rules"

    def rank(
        self,
        user_profile: Dict[str, Any],
        candidates: List[Dict[str, Any]],
        impression_id: int,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        t0 = time.perf_counter()
        if not candidates:
            return [], {
                "latency_ms": 0.0,
                "tokens_in": 0,
                "tokens_out": 0,
                "parse_failed": False,
                "missing_candidates": 0,
                "distinct_scores": 0,
                "cache_hit": False,
                "model_name": "rules_ebnerd_v1",
                "prompt_version": None,
            }

        interests = [str(i).strip() for i in (user_profile.get("interests") or []) if str(i).strip()]
        history_titles = [
            str(t).strip() for t in (user_profile.get("history_titles") or []) if str(t).strip()
        ]
        interest_set = {i.lower() for i in interests}

        query_raw = " ".join(interests + history_titles)
        query_tokens = list(dict.fromkeys(tokenize_danish(query_raw)))

        docs_tokens = [
            tokenize_danish(
                f"{cand.get('title', '')} {cand.get('summary', '')} {cand.get('category', '')}"
            )
            for cand in candidates
        ]
        bm25_scores = compute_bm25_scores(
            query_tokens,
            docs_tokens,
            k1=RULES_BM25_K1,
            b=RULES_BM25_B,
        )

        pub_dates = [
            dt for cand in candidates if (dt := _parse_iso_datetime(cand.get("published_time"))) is not None
        ]
        newest_dt = max(pub_dates) if pub_dates else None

        scored: List[Tuple[Dict[str, Any], Optional[float]]] = []
        for idx, cand in enumerate(candidates):
            cat = str(cand.get("category") or "").strip().lower()
            cat_match = 1.0 if cat in interest_set else 0.0
            relevance = RULES_W_CATEGORY * cat_match + RULES_W_BM25 * bm25_scores[idx]

            dt = _parse_iso_datetime(cand.get("published_time"))
            if dt is None or newest_dt is None:
                recency = 0.0
            else:
                age_days = max(0.0, (newest_dt - dt).total_seconds() / 86400.0)
                recency = max(0.0, 1.0 - age_days / 7.0)

            final_score = RULES_W_RELEVANCE * relevance + RULES_W_RECENCY * recency
            scored.append((cand, float(final_score)))

        ranked = _sort_and_rank(scored)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        distinct_scores = len({it["score"] for it in ranked if it["score"] is not None})
        return ranked, {
            "latency_ms": latency_ms,
            "tokens_in": 0,
            "tokens_out": 0,
            "parse_failed": False,
            "missing_candidates": 0,
            "distinct_scores": distinct_scores,
            "cache_hit": False,
            "model_name": "rules_ebnerd_v1",
            "prompt_version": None,
        }


class MultilingualEmbeddingRanker:
    """Multilingual SentenceTransformer cosine ranker with on-disk article embedding cache."""

    name = "embedding"

    def __init__(
        self,
        encoder: Any = None,
        *,
        model_name: str = MULTILINGUAL_MODEL_NAME,
        cache_dir: Optional[Path] = None,
        batch_size: int = 32,
        use_cache: bool = True,
    ) -> None:
        self.model_name = model_name
        self.cache_dir = Path(cache_dir) if cache_dir is not None else DEFAULT_EBNERD_EMBEDDING_CACHE_DIR
        self.batch_size = int(batch_size)
        self.use_cache = use_cache
        self._encoder = encoder

    def _get_encoder(self) -> Any:
        if self._encoder is None:
            from sentence_transformers import SentenceTransformer

            self._encoder = SentenceTransformer(self.model_name, device="cpu")
        return self._encoder

    @staticmethod
    def candidate_text(cand: Dict[str, Any]) -> str:
        return f"{cand.get('title', '')}. {cand.get('summary', '')}"

    def _cache_path(self, article_id: Any, text: str) -> Path:
        raw = f"{self.model_name}{article_id}{text}".encode("utf-8")
        digest = hashlib.sha256(raw).hexdigest()
        return self.cache_dir / f"{digest}.json"

    def _read_cached_vector(self, article_id: Any, text: str) -> Optional[List[float]]:
        if not self.use_cache:
            return None
        path = self._cache_path(article_id, text)
        if not path.exists():
            return None
        try:
            vec = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(vec, list) and vec:
                return [float(x) for x in vec]
        except Exception:
            return None
        return None

    def _write_cached_vector(self, article_id: Any, text: str, vec: List[float]) -> None:
        if not self.use_cache:
            return
        _atomic_write_json(self._cache_path(article_id, text), vec)

    @staticmethod
    def _to_float_list(vec: Any) -> List[float]:
        if hasattr(vec, "tolist"):
            vec = vec.tolist()
        return [float(x) for x in vec]

    def rank(
        self,
        user_profile: Dict[str, Any],
        candidates: List[Dict[str, Any]],
        impression_id: int,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        t0 = time.perf_counter()
        if not candidates:
            return [], {
                "latency_ms": 0.0,
                "tokens_in": 0,
                "tokens_out": 0,
                "parse_failed": False,
                "missing_candidates": 0,
                "distinct_scores": 0,
                "cache_hits": 0,
                "cache_misses": 0,
                "cache_hit": False,
                "model_name": self.model_name,
                "prompt_version": None,
            }

        encoder = self._get_encoder()
        profile_text = str(user_profile.get("need_text") or "")
        prof_vec = self._to_float_list(
            encoder.encode([profile_text], normalize_embeddings=True, batch_size=self.batch_size)[0]
        )

        cand_vecs: List[Optional[List[float]]] = [None] * len(candidates)
        miss_indices: List[int] = []
        miss_texts: List[str] = []
        cache_hits = 0

        for idx, cand in enumerate(candidates):
            text = self.candidate_text(cand)
            cached = self._read_cached_vector(cand["article_id"], text)
            if cached is not None:
                cand_vecs[idx] = cached
                cache_hits += 1
            else:
                miss_indices.append(idx)
                miss_texts.append(text)

        cache_misses = len(miss_indices)
        if miss_texts:
            encoded_misses = encoder.encode(
                miss_texts,
                normalize_embeddings=True,
                batch_size=self.batch_size,
            )
            for idx, raw_vec in zip(miss_indices, encoded_misses):
                vec = self._to_float_list(raw_vec)
                cand_vecs[idx] = vec
                self._write_cached_vector(
                    candidates[idx]["article_id"],
                    self.candidate_text(candidates[idx]),
                    vec,
                )

        scored: List[Tuple[Dict[str, Any], Optional[float]]] = []
        for idx, cand in enumerate(candidates):
            vec = cand_vecs[idx] or []
            sim = float(sum(a * b for a, b in zip(prof_vec, vec)))
            scored.append((cand, sim))

        ranked = _sort_and_rank(scored)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        distinct_scores = len({it["score"] for it in ranked if it["score"] is not None})
        return ranked, {
            "latency_ms": latency_ms,
            "tokens_in": 0,
            "tokens_out": 0,
            "parse_failed": False,
            "missing_candidates": 0,
            "distinct_scores": distinct_scores,
            "cache_hits": cache_hits,
            "cache_misses": cache_misses,
            "cache_hit": cache_misses == 0 and cache_hits > 0,
            "model_name": self.model_name,
            "prompt_version": None,
        }


def load_ebnerd_prompt(
    prompt_version: str = DEFAULT_BATCH_PROMPT_VERSION,
    prompts_dir: Path = PROMPTS_DIR,
) -> Tuple[str, str]:
    path = prompts_dir / f"{prompt_version}.txt"
    if not path.exists():
        raise FileNotFoundError(f"EB-NeRD prompt template not found: {path}")
    text = path.read_text(encoding="utf-8")
    if "[SYSTEM]" not in text or "[USER]" not in text:
        raise ValueError(f"Prompt template {path} must define [SYSTEM] and [USER] blocks.")
    sys_part, usr_part = text.split("[SYSTEM]", 1)[1].split("[USER]", 1)
    return sys_part.strip(), usr_part.strip()


def shuffle_candidates_for_prompt(
    candidates: Sequence[Dict[str, Any]],
    impression_id: int,
) -> List[Dict[str, Any]]:
    """Deterministically shuffle candidate order per impression to mitigate position bias."""
    seed = int.from_bytes(
        hashlib.sha256(f"{impression_id}:llm_prompt".encode("utf-8")).digest(),
        "big",
    )
    items = sorted(candidates, key=lambda c: int(c["article_id"]))
    random.Random(seed).shuffle(items)
    return items


def parse_batch_llm_scores(
    raw_text: str,
    expected_ids: Set[int],
) -> Tuple[Dict[int, int], bool]:
    """Parse {"scores": [{"id": int, "score": int 0-100}, ...]}. Returns (scores_map, valid_json)."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        return {}, False

    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = _CODE_FENCE_START_RE.sub("", cleaned, count=1)
        cleaned = _CODE_FENCE_END_RE.sub("", cleaned, count=1).strip()

    parsed: Any = None
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        first_brace = cleaned.find("{")
        if first_brace == -1:
            return {}, False
        try:
            parsed, _ = json.JSONDecoder().raw_decode(cleaned, idx=first_brace)
        except json.JSONDecodeError:
            return {}, False

    if isinstance(parsed, dict):
        entries = parsed.get("scores")
    elif isinstance(parsed, list):
        entries = parsed
    else:
        return {}, False

    if not isinstance(entries, list):
        return {}, False

    out: Dict[int, int] = {}
    for item in entries:
        if not isinstance(item, dict):
            continue
        raw_id = item.get("id")
        if isinstance(raw_id, bool):
            continue
        try:
            aid = int(raw_id)
        except (TypeError, ValueError):
            continue
        if aid not in expected_ids or aid in out:
            continue

        raw_score = item.get("score")
        if isinstance(raw_score, bool) or not isinstance(raw_score, int):
            continue
        if raw_score < 0 or raw_score > 100:
            continue
        out[aid] = raw_score

    return out, True


class OllamaBatchLLMRanker:
    """Sequential batched listwise LLM judge using local Ollama /api/chat."""

    name = "llm"

    def __init__(
        self,
        *,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        prompt_version: str = DEFAULT_BATCH_PROMPT_VERSION,
        cache_dir: Optional[Path] = None,
        prompts_dir: Optional[Path] = None,
        http_client: Optional[httpx.Client] = None,
        timeout_seconds: float = 120.0,
        use_cache: bool = True,
    ) -> None:
        self.base_url = (
            base_url or os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL)
        ).rstrip("/")
        self.model = (model or os.getenv("EBNERD_LLM_MODEL", DEFAULT_OLLAMA_MODEL)).strip()
        self.prompt_version = prompt_version
        self.cache_dir = Path(cache_dir) if cache_dir is not None else DEFAULT_EBNERD_LLM_CACHE_DIR
        self.prompts_dir = Path(prompts_dir) if prompts_dir is not None else PROMPTS_DIR
        self.timeout_seconds = float(timeout_seconds)
        self.use_cache = use_cache
        self._injected_http_client = http_client
        self._owned_http_client: Optional[httpx.Client] = None
        self._system_prompt, self._user_template = load_ebnerd_prompt(
            prompt_version=self.prompt_version,
            prompts_dir=self.prompts_dir,
        )

    def _get_http_client(self) -> httpx.Client:
        if self._injected_http_client is not None:
            return self._injected_http_client
        if self._owned_http_client is None:
            self._owned_http_client = httpx.Client(
                trust_env=_use_env_proxy(self.base_url),
                timeout=self.timeout_seconds,
            )
        return self._owned_http_client

    def close(self) -> None:
        if self._owned_http_client is not None:
            self._owned_http_client.close()
            self._owned_http_client = None

    def _cache_path(self, impression_id: int) -> Path:
        raw = f"{impression_id}:{self.model}:{self.prompt_version}".encode("utf-8")
        digest = hashlib.sha256(raw).hexdigest()
        return self.cache_dir / f"{digest}.json"

    def _read_cache(self, impression_id: int) -> Optional[Dict[str, Any]]:
        if not self.use_cache:
            return None
        path = self._cache_path(impression_id)
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
        if not isinstance(payload, dict):
            return None
        if (
            payload.get("impression_id") != impression_id
            or payload.get("model_name") != self.model
            or payload.get("prompt_version") != self.prompt_version
            or not isinstance(payload.get("scores"), dict)
        ):
            return None
        return payload

    def _write_cache(self, impression_id: int, payload: Dict[str, Any]) -> None:
        if not self.use_cache:
            return
        _atomic_write_json(self._cache_path(impression_id), payload)

    def build_messages(
        self,
        user_profile: Dict[str, Any],
        candidates: List[Dict[str, Any]],
        impression_id: int,
    ) -> Tuple[str, str]:
        interests = [str(i) for i in (user_profile.get("interests") or []) if str(i).strip()]
        history = [str(h) for h in (user_profile.get("history_titles") or []) if str(h).strip()]
        shuffled = shuffle_candidates_for_prompt(candidates, impression_id)

        cand_lines: List[str] = []
        for cand in shuffled:
            aid = int(cand["article_id"])
            cat = _sanitize_prompt_field(cand.get("category") or "")
            title = _sanitize_prompt_field(cand.get("title") or "")
            summary = _sanitize_prompt_field(cand.get("summary") or "")
            cand_lines.append(
                f"- id: {aid} | category: {cat} | title: {title} | summary: {summary}"
            )

        hist_lines = [f"- {_sanitize_prompt_field(h)}" for h in history]
        values = {
            "interests": ", ".join(_sanitize_prompt_field(i) for i in interests) or "none",
            "history_titles": "\n".join(hist_lines) if hist_lines else "- none",
            "candidates_block": "\n".join(cand_lines),
        }
        user_prompt = _PLACEHOLDER_RE.sub(lambda m: values[m.group(1)], self._user_template)
        return self._system_prompt, user_prompt

    def _call_ollama_once(self, system: str, user: str) -> Tuple[str, int, int, float]:
        client = self._get_http_client()
        url = f"{self.base_url}/api/chat"
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "think": False,
            "format": "json",
            "options": {
                "temperature": 0,
                "num_ctx": 4096,
                "num_predict": 512,
            },
        }
        t0 = time.perf_counter()
        resp = client.post(url, json=body)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if resp.status_code == 500:
            raise _OllamaPredictionError(
                f"Ollama HTTP 500: {resp.text[:300]}",
                latency_ms=elapsed_ms,
            )
        if resp.status_code != 200:
            raise RuntimeError(f"Ollama HTTP {resp.status_code}: {resp.text[:300]}")
        data = resp.json()
        msg = data.get("message") or {}
        content = str(msg.get("content") or "")
        tokens_in = int(data.get("prompt_eval_count") or 0)
        tokens_out = int(data.get("eval_count") or 0)
        return content, tokens_in, tokens_out, elapsed_ms

    def rank(
        self,
        user_profile: Dict[str, Any],
        candidates: List[Dict[str, Any]],
        impression_id: int,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        if not candidates:
            return [], {
                "latency_ms": 0.0,
                "tokens_in": 0,
                "tokens_out": 0,
                "parse_failed": False,
                "missing_candidates": 0,
                "distinct_scores": 0,
                "cache_hit": False,
                "model_name": self.model,
                "prompt_version": self.prompt_version,
            }

        expected_ids = {int(c["article_id"]) for c in candidates}
        cached = self._read_cache(impression_id)
        if cached is not None:
            scores_dict = cached["scores"]
            scored_rows = [
                (
                    c,
                    float(scores_dict[str(c["article_id"])])
                    if scores_dict.get(str(c["article_id"])) is not None
                    else None,
                )
                for c in candidates
            ]
            ranked = _sort_and_rank(scored_rows)
            distinct_scores = len({it["score"] for it in ranked if it["score"] is not None})
            return ranked, {
                "latency_ms": float(cached.get("latency_ms") or 0.0),
                "tokens_in": int(cached.get("tokens_in") or 0),
                "tokens_out": int(cached.get("tokens_out") or 0),
                "parse_failed": bool(cached.get("parse_failed", False)),
                "missing_candidates": int(cached.get("missing_candidates") or 0),
                "distinct_scores": distinct_scores,
                "cache_hit": True,
                "model_name": self.model,
                "prompt_version": self.prompt_version,
            }

        system, user = self.build_messages(user_profile, candidates, impression_id)
        total_in = 0
        total_out = 0
        total_ms = 0.0
        best_scores: Dict[int, int] = {}
        final_valid_json = False

        for attempt in range(2):
            try:
                raw_text, tin, tout, call_ms = self._call_ollama_once(system, user)
            except _OllamaPredictionError as exc:
                total_ms = round(total_ms + exc.latency_ms, 2)
                if attempt == 0:
                    continue
                break
            total_in += tin
            total_out += tout
            total_ms = round(total_ms + call_ms, 2)

            parsed_scores, valid_json = parse_batch_llm_scores(raw_text, expected_ids)
            if valid_json:
                final_valid_json = True
            if len(parsed_scores) >= len(best_scores):
                best_scores = parsed_scores
            if valid_json and len(parsed_scores) == len(expected_ids):
                break
            if attempt == 0:
                continue

        missing_count = len(expected_ids) - len(best_scores)
        parse_failed = (not final_valid_json) or (missing_count > 0)

        scores_serializable = {
            str(int(c["article_id"])): (
                int(best_scores[int(c["article_id"])])
                if int(c["article_id"]) in best_scores
                else None
            )
            for c in candidates
        }
        cache_payload = {
            "impression_id": impression_id,
            "model_name": self.model,
            "prompt_version": self.prompt_version,
            "scores": scores_serializable,
            "tokens_in": total_in,
            "tokens_out": total_out,
            "latency_ms": total_ms,
            "parse_failed": parse_failed,
            "missing_candidates": missing_count,
        }
        self._write_cache(impression_id, cache_payload)

        scored_rows = [
            (
                c,
                float(best_scores[int(c["article_id"])])
                if int(c["article_id"]) in best_scores
                else None,
            )
            for c in candidates
        ]
        ranked = _sort_and_rank(scored_rows)
        distinct_scores = len({it["score"] for it in ranked if it["score"] is not None})
        return ranked, {
            "latency_ms": total_ms,
            "tokens_in": total_in,
            "tokens_out": total_out,
            "parse_failed": parse_failed,
            "missing_candidates": missing_count,
            "distinct_scores": distinct_scores,
            "cache_hit": False,
            "model_name": self.model,
            "prompt_version": self.prompt_version,
        }


class RandomEBNerdRanker:
    """Deterministic seeded random floor baseline per impression."""

    name = "random"

    def rank(
        self,
        user_profile: Dict[str, Any],
        candidates: List[Dict[str, Any]],
        impression_id: int,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        t0 = time.perf_counter()
        if not candidates:
            return [], {
                "latency_ms": 0.0,
                "tokens_in": 0,
                "tokens_out": 0,
                "parse_failed": False,
                "missing_candidates": 0,
                "distinct_scores": 0,
                "cache_hit": False,
                "model_name": "random_floor",
                "prompt_version": None,
            }

        seed = int.from_bytes(
            hashlib.sha256(f"{impression_id}:random_floor".encode("utf-8")).digest(),
            "big",
        )
        rng = random.Random(seed)
        # Assign scores in article_id order so scores depend only on IDs, never input list order.
        ordered_cands = sorted(candidates, key=lambda c: int(c["article_id"]))
        scored = [(cand, round(rng.random(), 6)) for cand in ordered_cands]
        ranked = _sort_and_rank(scored)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        distinct_scores = len({it["score"] for it in ranked if it["score"] is not None})
        return ranked, {
            "latency_ms": latency_ms,
            "tokens_in": 0,
            "tokens_out": 0,
            "parse_failed": False,
            "missing_candidates": 0,
            "distinct_scores": distinct_scores,
            "cache_hit": False,
            "model_name": "random_floor",
            "prompt_version": None,
        }

