"""
Fetch recent paper metadata about time series forecasting from arXiv (no API key).
For production search across the whole web, use an official Search API + respect ToS.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import List
from urllib.parse import urlencode

import requests

ARXIV_API = "http://export.arxiv.org/api/query"


@dataclass
class PaperSnippet:
    title: str
    summary: str
    published: str
    link: str


def fetch_recent_timeseries_forecasting_papers(
    max_results: int = 10,
    query: str = "time series forecasting",
) -> List[PaperSnippet]:
    """
    Return recent arXiv entries matching `query`, newest first (by submission).
    """
    params = {
        "search_query": f"all:{query}",
        "start": 0,
        "max_results": max_results,
        "sortBy": "submittedDate",
        "sortOrder": "descending",
    }
    url = f"{ARXIV_API}?{urlencode(params)}"
    r = requests.get(url, timeout=30)
    r.raise_for_status()

    # arXiv Atom namespace
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    root = ET.fromstring(r.content)
    out: List[PaperSnippet] = []
    for entry in root.findall("atom:entry", ns):
        title = (entry.findtext("atom:title", default="", namespaces=ns) or "").strip()
        summary = (entry.findtext("atom:summary", default="", namespaces=ns) or "").strip()
        published = (entry.findtext("atom:published", default="", namespaces=ns) or "").strip()
        link_el = entry.find("atom:id", ns)
        link = (link_el.text or "").strip() if link_el is not None else ""
        out.append(PaperSnippet(title=title, summary=summary, published=published, link=link))
    return out


def format_papers_for_prompt(papers: List[PaperSnippet], max_chars: int = 7000) -> str:
    """Compact text for an LLM: titles, dates, links, abstracts (truncated by max_chars)."""
    parts: List[str] = []
    total = 0
    for i, p in enumerate(papers, start=1):
        block = (
            f"Paper {i}: {p.title}\n"
            f"Published: {p.published}\nLink: {p.link}\n"
            f"Abstract: {p.summary}\n"
        )
        if total + len(block) > max_chars:
            break
        parts.append(block)
        total += len(block)
    return "\n---\n".join(parts)