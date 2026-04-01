import os
import pathlib
from dataclasses import dataclass
from typing import List, Optional, Dict, Any

import httpx
import pandas as pd
from urllib.parse import quote

from .embeddings import embed_texts


PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
XLS_PATH = PROJECT_ROOT / "dynasties database.xls"


@dataclass
class Dynasty:
    id: int
    name: str
    sport: Optional[str]
    team_or_individual: Optional[str]
    start_year: Optional[int]
    end_year: Optional[int]
    raw_row: Dict[str, Any]
    summary: Optional[str] = None
    embedding: Optional[List[float]] = None


def _fetch_wikipedia_summary(name: str, sport: Optional[str]) -> Optional[str]:
    """
    Try to fetch a short summary from Wikipedia for the dynasty.
    """
    query = f"{name} {sport or ''}".strip()
    safe_title = quote(query.replace(" ", "_"))
    url = "https://en.wikipedia.org/api/rest_v1/page/summary/" + safe_title
    try:
        resp = httpx.get(url, timeout=5.0)
        if resp.status_code != 200:
            return None
        data = resp.json()
        extract = data.get("extract")
        return extract
    except Exception:
        return None


def _enrich_with_claude(base_text: str, wiki_summary: Optional[str]) -> Optional[str]:
    """
    Optionally call Claude to produce a focused, 2–3 sentence dynasty description.
    """
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        return None

    try:
        from anthropic import Anthropic  # type: ignore
    except ImportError:
        return None

    client = Anthropic(api_key=api_key)
    pieces = [base_text]
    if wiki_summary:
        pieces.append(f"External summary: {wiki_summary}")
    prompt = "\n\n".join(pieces)

    try:
        msg = client.messages.create(
            model=os.getenv("CLAUDE_MODEL", "claude-sonnet-4-6"),
            max_tokens=180,
            temperature=0.2,
            system=(
                "You are helping build a sports dynasties search engine. "
                "Given raw data and optional external summary, write a concise 2–3 sentence description "
                "that highlights why this team or athlete is considered a dynasty: era, sport, key achievements."
            ),
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
        )
        # anthropic 0.85 messages API returns a list of content blocks
        parts = msg.content
        text_chunks = [p.text for p in parts if getattr(p, "type", None) == "text"]
        return " ".join(text_chunks).strip() or None
    except Exception:
        return None


def _normalize_year(value: Any) -> Optional[int]:
    try:
        if pd.isna(value):
            return None
        return int(value)
    except Exception:
        return None


def load_dynasties() -> List[Dynasty]:
    """
    Load dynasties from the XLS file and normalize core fields.

    NOTE: The exact column names depend on your spreadsheet.
    If they differ, update the column accessors below.
    """
    df = pd.read_excel(XLS_PATH, engine="xlrd")

    # Attempt to map flexible column names to our internal schema.
    col_map = {c.lower().strip(): c for c in df.columns}

    def pick(*candidates: str) -> Optional[str]:
        for cand in candidates:
            if cand in col_map:
                return col_map[cand]
        return None

    name_col = pick("dynasty", "name", "team")
    individual_col = pick("individual athlete", "individual", "athlete")
    sport_col = pick("sport", "league")
    toi_col = pick("type", "team/individual", "team_or_individual")
    start_col = pick("start_year", "start", "from", "dynasty period (start season)")
    end_col = pick("end_year", "end", "to", "dynasty period (end season)")

    dynasties: List[Dynasty] = []
    for idx, row in df.iterrows():
        # Use team name, falling back to individual athlete name
        name = None
        if name_col and not pd.isna(row.get(name_col)):
            name = str(row[name_col])
        if (not name or name == "nan") and individual_col and not pd.isna(row.get(individual_col)):
            name = str(row[individual_col])
        if not name or name == "nan":
            name = f"Dynasty {idx + 1}"
        raw_sport = str(row[sport_col]) if sport_col and not pd.isna(row[sport_col]) else None
        sport = raw_sport if raw_sport and len(raw_sport) < 60 else None
        toi = str(row[toi_col]) if toi_col and not pd.isna(row[toi_col]) else None
        start_year = _normalize_year(row[start_col]) if start_col else None
        end_year = _normalize_year(row[end_col]) if end_col else None

        dynasties.append(
            Dynasty(
                id=int(idx),
                name=name,
                sport=sport,
                team_or_individual=toi,
                start_year=start_year,
                end_year=end_year,
                raw_row=row.to_dict(),
            )
        )

    return dynasties


def enrich_and_embed_dynasties(dynasties: List[Dynasty]):
    """
    Enrich each dynasty with a textual description and compute embeddings.

    We build a compact textual representation from the spreadsheet fields,
    optionally enrich it with Wikipedia + Claude, then compute embeddings.
    """
    texts: List[str] = []
    for d in dynasties:
        parts = [d.name]
        if d.sport:
            parts.append(f"Sport: {d.sport}")
        if d.team_or_individual:
            parts.append(f"Type: {d.team_or_individual}")
        if d.start_year or d.end_year:
            parts.append(f"Years: {d.start_year or '?'}–{d.end_year or '?'}")
        # Include extra spreadsheet fields for better embeddings
        for key in ("Top Players", "Notable Characteristics"):
            val = d.raw_row.get(key)
            if val is not None and str(val) != "nan" and not (isinstance(val, float) and val != val):
                parts.append(str(val))
        d.summary = ". ".join(parts)

        texts.append(d.summary)

    import numpy as np

    matrix = embed_texts(texts)
    for d, vec in zip(dynasties, matrix):
        d.embedding = vec.astype(float).tolist()

