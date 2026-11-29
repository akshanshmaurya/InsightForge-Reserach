import asyncio
from pathlib import Path
import sys
import httpx

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.agents.summary_enricher import SummaryEnricher, clean_summary_text

LONG_TEXT_A = (
    "Quantum hardware engineers demonstrated error-mitigated logical qubits operating across "
    "modular cryogenic interconnects with 35% higher gate fidelity, paving the way for "
    "enterprise-scale chemical simulation workloads and sovereign security deployments."
)

LONG_TEXT_B = (
    "Hospital networks expanded genomic screening workflows using automated bioinformatics "
    "pipelines, reducing diagnostic turnaround from ten days to forty-eight hours across "
    "thirty regional oncology centers while meeting strict clinical governance audits."
)


def test_clean_summary_text_strips_html_and_boilerplate():
    raw = (
        "<p>Semiconductor foundries expanded 2nm capacity by 30% in Q4 across Asia and Europe, "
        "boosting automotive and datacenter accelerator supply chains worldwide. "
        "We use cookies to improve your experience. "
        "The post Chip Expansion News appeared first on TechSite.</p> Read more"
    )
    cleaned = clean_summary_text(raw, max_chars=600)
    assert "<p>" not in cleaned
    assert "appeared first on" not in cleaned.lower()
    assert "we use cookies" not in cleaned.lower()
    assert not cleaned.lower().endswith("read more")
    assert "Semiconductor foundries expanded 2nm capacity" in cleaned


def test_summary_enricher_precedence_and_blocked_pages(tmp_path):
    fetch_calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        fetch_calls.append(url)
        if "meta-article" in url:
            html = (
                f'<html><head><meta property="og:description" content="{LONG_TEXT_A} Read more"></head>'
                "<body><p>Short body.</p></body></html>"
            )
            return httpx.Response(200, text=html, request=request)
        if "para-article" in url:
            html = (
                "<html><head><meta name='description' content='Too short'></head>"
                "<body><article>"
                f"<p>{LONG_TEXT_B}</p>"
                "<p>Subscribe to our newsletter for weekly updates.</p>"
                "<p>The post Example appeared first on NewsSite.</p>"
                "</article></body></html>"
            )
            return httpx.Response(200, text=html, request=request)
        if "redirect-source" in url:
            return httpx.Response(
                302,
                headers={"Location": "https://publisher.example.com/meta-article"},
                request=request,
            )
        if "blocked-cf" in url:
            return httpx.Response(403, text="Attention Required! | Cloudflare", request=request)
        if "consent-wall" in url:
            return httpx.Response(
                200,
                text="<html><body>Before you continue to Google, please accept cookies.</body></html>",
                request=request,
            )
        return httpx.Response(404, text="Not found", request=request)

    transport = httpx.MockTransport(handler)
    enricher = SummaryEnricher(
        cache_dir=tmp_path / "cache",
        min_summary_chars=200,
        max_summary_chars=600,
        min_domain_interval=0.0,
        client_factory=lambda: httpx.AsyncClient(transport=transport, follow_redirects=True),
    )

    articles = [
        {"id": "a_rss", "title": "RSS OK", "url": "https://example.com/1", "summary": LONG_TEXT_A},
        {
            "id": "a_ce",
            "title": "Content Encoded",
            "url": "https://example.com/2",
            "summary": "Short RSS snippet.",
            "content_encoded": f"<p>{LONG_TEXT_B}</p><p>The post Test appeared first on Blog.</p>",
        },
        {"id": "a_meta", "title": "Meta Page", "url": "https://news.example.com/redirect-source", "summary": "Short"},
        {"id": "a_para", "title": "Article Text", "url": "https://publisher.example.com/para-article", "summary": "Short"},
        {"id": "a_403", "title": "Blocked 403", "url": "https://blocked.example.com/blocked-cf", "summary": "Short"},
        {"id": "a_consent", "title": "Consent Wall", "url": "https://consent.example.com/consent-wall", "summary": "Short"},
    ]

    out = asyncio.run(enricher.enrich_articles(articles))
    by_id = {a["id"]: a for a in out}

    assert by_id["a_rss"]["summary_source"] == "rss"
    assert by_id["a_rss"]["page_blocked"] is False

    assert by_id["a_ce"]["summary_source"] == "content_encoded"
    assert "appeared first on" not in by_id["a_ce"]["summary"].lower()
    assert len(by_id["a_ce"]["summary"]) >= 200

    assert by_id["a_meta"]["summary_source"] == "page_meta"
    assert len(by_id["a_meta"]["summary"]) >= 200

    assert by_id["a_para"]["summary_source"] == "page_text"
    assert "subscribe to our newsletter" not in by_id["a_para"]["summary"].lower()
    assert len(by_id["a_para"]["summary"]) >= 200

    assert by_id["a_403"]["page_blocked"] is True
    assert by_id["a_403"]["summary"] == ""

    assert by_id["a_consent"]["page_blocked"] is True
    assert by_id["a_consent"]["summary"] == ""

    # RSS and content_encoded should NOT trigger HTTP fetches
    assert not any("example.com/1" in u or "example.com/2" in u for u in fetch_calls)

    # Second pass hits disk cache without triggering ANY new HTTP requests
    initial_call_count = len(fetch_calls)
    out_cached = asyncio.run(enricher.enrich_articles(articles))
    assert len(fetch_calls) == initial_call_count
    assert {a["id"]: a["summary_source"] for a in out_cached} == {a["id"]: a["summary_source"] for a in out}
