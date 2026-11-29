import uuid
import datetime
from typing import Dict, Any, List, Optional, Callable
from .base_agent import BaseAgent
from ..services.llm_service import llm_service

class ReportAgent(BaseAgent):
    def __init__(self):
        super().__init__(name="Report & Newsletter Agent", role="Executive Synthesis & Distribution")

    def _generate_responsive_html_newsletter(
        self, industry: str, edition: str, date_str: str,
        exec_summary: str, sentiment: Dict[str, Any], articles: List[Dict[str, Any]]
    ) -> str:
        avg_score = sentiment.get("average_score", 0.0)
        market_signal = sentiment.get("market_signal", "Neutral / Balanced")
        signal_color = sentiment.get("signal_color", "teal")
        
        # Color mapping for email
        badge_bg = "#10b981" if "Bullish" in market_signal or "Optimism" in market_signal else ("#f43f5e" if "Bearish" in market_signal else "#f59e0b")

        stories_html = ""
        for art in articles[:5]:
            sent_label = art.get("sentiment_label", "Neutral")
            sent_badge_color = "#10b981" if sent_label == "Positive" else ("#f43f5e" if sent_label == "Negative" else "#64748b")
            cred = int(art.get("credibility_score", 0.85) * 100)
            
            stories_html += f"""
            <div style="margin-bottom: 24px; padding: 20px; background-color: #ffffff; border-radius: 12px; border: 1px solid #e2e8f0; box-shadow: 0 1px 3px rgba(0,0,0,0.05);">
                <div style="margin-bottom: 8px;">
                    <span style="display: inline-block; font-size: 11px; font-weight: 700; color: #ffffff; background-color: {sent_badge_color}; padding: 3px 8px; border-radius: 20px; text-transform: uppercase;">
                        {sent_label}
                    </span>
                    <span style="display: inline-block; font-size: 11px; font-weight: 600; color: #475569; background-color: #f1f5f9; padding: 3px 8px; border-radius: 20px; margin-left: 6px;">
                        {art.get('source', 'Trusted Source')} &bull; {cred}% Credibility
                    </span>
                </div>
                <h3 style="margin: 0 0 10px 0; font-size: 18px; font-weight: 700; color: #0f172a; line-height: 1.4;">
                    {art.get('clean_title') or art.get('title')}
                </h3>
                <p style="margin: 0 0 14px 0; font-size: 14px; color: #475569; line-height: 1.6;">
                    {art.get('summary', '')}
                </p>
                <a href="{art.get('url', '#')}" target="_blank" style="display: inline-block; font-size: 13px; font-weight: 600; color: #4f46e5; text-decoration: none;">
                    Read Verified Analysis &rarr;
                </a>
            </div>
            """

        html = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>InsightForge AI Newsletter - {industry}</title>
</head>
<body style="margin: 0; padding: 0; background-color: #f8fafc; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; color: #1e293b;">
    <table width="100%" cellpadding="0" cellspacing="0" style="background-color: #f8fafc; padding: 32px 16px;">
        <tr>
            <td align="center">
                <table width="640" cellpadding="0" cellspacing="0" style="max-width: 640px; width: 100%; background-color: #ffffff; border-radius: 16px; overflow: hidden; border: 1px solid #e2e8f0; box-shadow: 0 4px 12px rgba(0,0,0,0.06);">
                    
                    <!-- Header -->
                    <tr>
                        <td style="padding: 36px 36px 28px 36px; background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%); color: #ffffff;">
                            <div style="font-size: 12px; font-weight: 700; letter-spacing: 1.5px; text-transform: uppercase; color: #818cf8; margin-bottom: 8px;">
                                INSIGHTFORGE AI &bull; EXECUTIVE INTELLIGENCE
                            </div>
                            <h1 style="margin: 0 0 8px 0; font-size: 28px; font-weight: 800; color: #ffffff; letter-spacing: -0.5px;">
                                {industry} Brief
                            </h1>
                            <div style="font-size: 14px; color: #cbd5e1;">
                                {edition} &bull; {date_str}
                            </div>
                        </td>
                    </tr>

                    <!-- Key Metrics Ribbon -->
                    <tr>
                        <td style="padding: 20px 36px; background-color: #f1f5f9; border-bottom: 1px solid #e2e8f0;">
                            <table width="100%" cellpadding="0" cellspacing="0">
                                <tr>
                                    <td width="33%" align="center" style="border-right: 1px solid #cbd5e1; padding: 0 12px;">
                                        <div style="font-size: 11px; font-weight: 600; color: #64748b; text-transform: uppercase;">Market Signal</div>
                                        <div style="font-size: 15px; font-weight: 700; color: {badge_bg}; margin-top: 4px;">{market_signal}</div>
                                    </td>
                                    <td width="33%" align="center" style="border-right: 1px solid #cbd5e1; padding: 0 12px;">
                                        <div style="font-size: 11px; font-weight: 600; color: #64748b; text-transform: uppercase;">Sentiment Score</div>
                                        <div style="font-size: 15px; font-weight: 700; color: #0f172a; margin-top: 4px;">{avg_score:+.2f}</div>
                                    </td>
                                    <td width="34%" align="center" style="padding: 0 12px;">
                                        <div style="font-size: 11px; font-weight: 600; color: #64748b; text-transform: uppercase;">Articles Ingested</div>
                                        <div style="font-size: 15px; font-weight: 700; color: #0f172a; margin-top: 4px;">{len(articles)} Verified</div>
                                    </td>
                                </tr>
                            </table>
                        </td>
                    </tr>

                    <!-- Executive Summary Box -->
                    <tr>
                        <td style="padding: 32px 36px 20px 36px;">
                            <div style="padding: 20px; background-color: #eff6ff; border-left: 4px solid #3b82f6; border-radius: 8px;">
                                <h4 style="margin: 0 0 8px 0; font-size: 14px; font-weight: 700; color: #1e40af; text-transform: uppercase;">
                                    Executive Strategic Takeaway
                                </h4>
                                <p style="margin: 0; font-size: 14px; color: #1e3a8a; line-height: 1.6;">
                                    {exec_summary}
                                </p>
                            </div>
                        </td>
                    </tr>

                    <!-- Curated Stories -->
                    <tr>
                        <td style="padding: 10px 36px 32px 36px;">
                            <h2 style="font-size: 20px; font-weight: 800; color: #0f172a; margin: 0 0 20px 0; border-bottom: 2px solid #f1f5f9; padding-bottom: 8px;">
                                Curated Market Developments
                            </h2>
                            {stories_html}
                        </td>
                    </tr>

                    <!-- Footer -->
                    <tr>
                        <td style="padding: 28px 36px; background-color: #0f172a; color: #94a3b8; font-size: 12px; line-height: 1.6; border-top: 1px solid #1e293b;">
                            <p style="margin: 0 0 10px 0; font-weight: 600; color: #cbd5e1;">
                                InsightForge AI &bull; Multi-Agent Market Research & Automated Newsletter Generator
                            </p>
                            <p style="margin: 0 0 10px 0;">
                                Developed by Madhav Sharma, Akshansh Maurya &amp; Tejas Mishra | B.Tech CSE (2026-2027) GLA University
                            </p>
                            <p style="margin: 0; color: #64748b;">
                                You are receiving this automated market intelligence dispatch based on your subscription settings. To adjust alerts, visit your dashboard.
                            </p>
                        </td>
                    </tr>

                </table>
            </td>
        </tr>
    </table>
</body>
</html>"""
        return html

    async def run(self, state: Dict[str, Any], event_callback: Optional[Callable] = None) -> Dict[str, Any]:
        industry = state.get("industry", "Artificial Intelligence")
        verified_articles = state.get("verified_articles", [])
        sentiment_summary = state.get("sentiment_summary", {})
        
        self.log("Synthesizing multi-agent intelligence into structured reports and newsletter...", callback=event_callback)

        date_str = datetime.datetime.utcnow().strftime("%B %d, %Y")
        edition_name = f"Volume {datetime.datetime.utcnow().strftime('%y.%W')}"

        # Executive Summary Generation
        signal = sentiment_summary.get("market_signal", "Balanced")
        top_entities = ", ".join(sentiment_summary.get("top_entities", [])[:4]) or "Industry Leaders"
        
        exec_summary = (
            f"Cross-agent market intelligence indicates a {signal.lower()} trajectory across the {industry} sector. "
            f"Key institutional momentum is anchored around {top_entities}, with accelerated capital allocation toward "
            f"scalable infrastructure, efficiency optimizations, and enterprise-grade resilience."
        )

        # 1. Daily Market Report
        macro_takeaways = [
            {
                "topic": "Capital Allocation & Funding Velocity",
                "finding": f"Strategic transactions and venture capital rounds indicate sustained resilience across core {industry} ecosystems.",
                "impact": "High"
            },
            {
                "topic": "Technological Efficiency & Node Scaling",
                "finding": "Next-generation architectures are delivering measurable latency reductions and higher unit economics for enterprise deployments.",
                "impact": "Critical"
            },
            {
                "topic": "Governance, Auditing & Standards",
                "finding": "Cross-border regulatory bodies are crystallizing compliance criteria, rewarding organizations with transparent auditability.",
                "impact": "Medium"
            }
        ]

        category_breakdowns = [
            {
                "category": "Frontier Architectures & Innovation",
                "summary": "Rapid transition from monolithic systems toward modular, domain-specialized autonomous agents.",
                "article_count": len([a for a in verified_articles if "Positive" in a.get("sentiment_label", "")])
            },
            {
                "category": "Enterprise Adoption & Operationalization",
                "summary": "Deployment friction is easing as managed orchestration platforms standardize integration with enterprise data lakes.",
                "article_count": len(verified_articles)
            }
        ]

        risk_radar = [
            {"risk": "Hardware / Compute Availability Bottlenecks", "severity": "Moderate", "mitigation": "Multi-cloud procurement and open-weight model distillation."},
            {"risk": "Regulatory Compliance Shifts", "severity": "High", "mitigation": "Automated compliance auditing and data provenance verification."}
        ]

        opportunity_outlook = [
            {"opportunity": "Autonomous Domain Agents", "timeframe": "0-6 months", "potential": "Exponential enterprise productivity enhancement."},
            {"opportunity": "Edge Inference Optimization", "timeframe": "6-12 months", "potential": "Sovereign deployment with zero latency penalty."}
        ]

        daily_report = {
            "id": f"rep_{uuid.uuid4().hex[:8]}",
            "industry": industry,
            "report_type": "daily",
            "title": f"Daily Intelligence Brief: {industry} Market Dynamics",
            "executive_summary": exec_summary,
            "macro_takeaways": macro_takeaways,
            "category_breakdowns": category_breakdowns,
            "risk_radar": risk_radar,
            "opportunity_outlook": opportunity_outlook,
            "created_at": datetime.datetime.utcnow()
        }

        # 2. Weekly Industry Summary
        weekly_summary = {
            "id": f"rep_{uuid.uuid4().hex[:8]}",
            "industry": industry,
            "report_type": "weekly",
            "title": f"Weekly Strategic Radar: {industry} Macro Trends & Competitive Shifts",
            "executive_summary": (
                f"A retrospective review of weekly developments confirms expanding corporate adoption in {industry}. "
                f"Multi-agent workflows and automated intelligence are transitioning from experimental proofs-of-concept into "
                f"durable competitive moats for market leaders."
            ),
            "macro_takeaways": macro_takeaways,
            "category_breakdowns": category_breakdowns,
            "risk_radar": risk_radar,
            "opportunity_outlook": opportunity_outlook,
            "created_at": datetime.datetime.utcnow()
        }

        # 3. Responsive HTML Newsletter & Markdown
        html_newsletter = self._generate_responsive_html_newsletter(
            industry=industry,
            edition=edition_name,
            date_str=date_str,
            exec_summary=exec_summary,
            sentiment=sentiment_summary,
            articles=verified_articles
        )

        markdown_newsletter = f"""# InsightForge AI - {industry} Executive Brief
**Edition:** {edition_name} | **Date:** {date_str}  
**Market Signal:** {signal} | **Sentiment:** {sentiment_summary.get('average_score', 0.0):+.2f}

---

### Executive Strategic Takeaway
{exec_summary}

---

### Top Curated Intelligence
"""
        for art in verified_articles[:5]:
            markdown_newsletter += f"""
#### [{art.get('clean_title') or art.get('title')}]({art.get('url')})
*Source: {art.get('source')} | Credibility: {int(art.get('credibility_score', 0.85)*100)}% | Sentiment: {art.get('sentiment_label')}*

{art.get('summary')}

"""

        markdown_newsletter += """
---
*Generated by InsightForge AI Multi-Agent System (Madhav Sharma, Akshansh Maurya, Tejas Mishra)*
"""

        newsletter = {
            "id": f"nl_{uuid.uuid4().hex[:8]}",
            "industry": industry,
            "title": f"{industry} Market Pulse - {date_str}",
            "edition_name": edition_name,
            "html_content": html_newsletter,
            "markdown_content": markdown_newsletter,
            "key_metrics": {
                "sentiment_score": sentiment_summary.get("average_score", 0.0),
                "market_signal": signal,
                "articles_count": len(verified_articles)
            },
            "sent_count": 0,
            "created_at": datetime.datetime.utcnow()
        }

        self.log(
            "Report & Newsletter Agent successfully built Daily Brief, Weekly Strategic Radar, and Responsive HTML Email.",
            level="SUCCESS",
            callback=event_callback
        )

        state["daily_report"] = daily_report
        state["weekly_summary"] = weekly_summary
        state["newsletter"] = newsletter
        return state
