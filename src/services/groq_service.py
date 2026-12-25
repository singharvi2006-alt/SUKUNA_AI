"""Groq AI service for SUKUNA AI.

Provides two capabilities:
1. Research paper analysis (structured JSON profile).
2. AI-assisted journal reranking of TF-IDF candidates (research-scope fit).

Falls back gracefully when GROQ_API_KEY is missing/unavailable.
"""

import json
import logging
import os
from typing import Dict, Any, Optional, List

logger = logging.getLogger(__name__)

try:
    from groq import Groq
    _GROQ_AVAILABLE = True
except ImportError:  # pragma: no cover
    _GROQ_AVAILABLE = False

from config import GROQ_API_KEY, GROQ_MODEL, GROQ_REQUEST_TIMEOUT, GROQ_MAX_TOKENS, GROQ_TEMPERATURE


def is_groq_available() -> bool:
    return _GROQ_AVAILABLE and bool(GROQ_API_KEY)


class GroqService:
    def __init__(self):
        self.client = None
        if _GROQ_AVAILABLE and GROQ_API_KEY:
            try:
                self.client = Groq(api_key=GROQ_API_KEY, timeout=GROQ_REQUEST_TIMEOUT)
            except Exception as e:
                logger.warning("Failed to initialize Groq client: %s", e)
                self.client = None

    def analyze_paper(self, text: str) -> Dict[str, Any]:
        """Extract structured research profile from paper text."""
        if not self.client:
            return {"error": "Groq not available", "fallback": True}

        system = (
            "You are an academic research analyzer. Return ONLY valid JSON matching this schema: "
            "{\"title\": str, \"authors\": [str], \"abstract\": str, \"keywords\": [str], "
            "\"domain\": str, \"subdomain\": str, \"research_problem\": str, "
            "\"research_objectives\": [str], \"methodology\": str, \"techniques\": [str], "
            "\"datasets\": [str], \"key_findings\": [str], \"contributions\": [str], "
            "\"topics\": [str]}. Do not include markdown."
        )
        truncated = text[:6000]
        try:
            resp = self.client.chat.completions.create(
                model=GROQ_MODEL,
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": truncated}],
                temperature=GROQ_TEMPERATURE,
                max_completion_tokens=GROQ_MAX_TOKENS,
                response_format={"type": "json_object"},
            )
            content = resp.choices[0].message.content
            data = json.loads(content)
            return data
        except Exception as e:
            logger.warning("Groq analyze_paper failed: %s", e)
            return {"error": str(e), "fallback": True}

    def rerank_journals(self, paper_profile: Dict[str, Any], candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Rerank TF-IDF candidates by research-scope fit. Returns candidates with groq_score."""
        if not self.client or not candidates:
            return candidates
        # Build compact candidate list with a stable, non-zero index for each
        cand_text = []
        for c in candidates[:20]:
            cand_text.append({
                "idx": c.get("rank") if c.get("rank") is not None else candidates.index(c),
                "title": c.get("journal_title", ""),
                "subjects": c.get("subjects", ""),
                "keywords": c.get("keywords", ""),
                "description": c.get("description", ""),
            })
        system = (
            "You are an academic journal matching assistant. Given a research paper profile and "
            "candidate journals, score each candidate 0-100 for research-scope compatibility. "
            "Return ONLY valid JSON: {\"scores\": [{\"idx\": int, \"score\": int, \"reason\": str}]}."
        )
        user = json.dumps({"paper": paper_profile, "candidates": cand_text})
        try:
            resp = self.client.chat.completions.create(
                model=GROQ_MODEL,
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": user}],
                temperature=GROQ_TEMPERATURE,
                max_completion_tokens=GROQ_MAX_TOKENS,
                response_format={"type": "json_object"},
            )
            data = json.loads(resp.choices[0].message.content)
            scores = {s["idx"]: s for s in data.get("scores", [])}
            for c in candidates:
                idx = c.get("rank") if c.get("rank") is not None else candidates.index(c)
                if idx in scores:
                    c["groq_score"] = scores[idx].get("score", 0)
                    c["groq_reason"] = scores[idx].get("reason", "")
                else:
                    c["groq_score"] = None
            return candidates
        except Exception as e:
            logger.warning("Groq rerank failed: %s", e)
            return candidates


def get_groq_service() -> GroqService:
    return GroqService()
