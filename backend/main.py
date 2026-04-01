from typing import List, Optional, Dict
from dotenv import load_dotenv
import json
import pathlib

load_dotenv()

from fastapi import FastAPI, Query, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
import os

from anthropic import Anthropic  # type: ignore
from .data_loader import load_dynasties, enrich_and_embed_dynasties, Dynasty
from .embeddings import semantic_search


app = FastAPI(title="Sports Dynasties Semantic Search API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class DynastyOut(BaseModel):
    id: int
    name: str
    sport: Optional[str]
    team_or_individual: Optional[str]
    start_year: Optional[int]
    end_year: Optional[int]
    summary: Optional[str]
    championships: Optional[str]
    years_won: Optional[str]
    top_players: Optional[str]
    head_coach: Optional[str]
    owner: Optional[str]
    notable_characteristics: Optional[str]


class FiltersOut(BaseModel):
    sports: List[str]
    team_or_individual_values: List[str]
    min_year: Optional[int]
    max_year: Optional[int]


def _rewrite_query_with_claude(raw_query: str) -> str:
    """
    Use Claude to turn a short user query into a richer search description.
    Falls back to the raw query on any error.
    """
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        return raw_query

    try:
        client = Anthropic(api_key=api_key)
        msg = client.messages.create(
            model=os.getenv("CLAUDE_MODEL", "claude-sonnet-4-6"),
            max_tokens=120,
            temperature=0.2,
            system=(
                "You help rewrite user queries for a sports dynasties search engine. "
                "Given a short query, output a single concise sentence describing the intended dynasty: "
                "sport, team or individual, era, and what made them dominant. "
                "Return only the sentence, no extra commentary."
            ),
            messages=[{"role": "user", "content": raw_query}],
        )
        parts = msg.content
        text_chunks = [p.text for p in parts if getattr(p, "type", None) == "text"]
        rewritten = " ".join(text_chunks).strip()
        return rewritten or raw_query
    except Exception:
        return raw_query


dynasties: List[Dynasty] = load_dynasties()
enrich_and_embed_dynasties(dynasties)
emb_matrix = np.array([d.embedding for d in dynasties if d.embedding is not None])
emb_index_to_dynasty_id = [d.id for d in dynasties if d.embedding is not None]


@app.get("/filters", response_model=FiltersOut)
def get_filters():
    sports = sorted({d.sport for d in dynasties if d.sport})
    toi = sorted({d.team_or_individual for d in dynasties if d.team_or_individual})
    years = [y for d in dynasties for y in (d.start_year, d.end_year) if y is not None]
    min_year = min(years) if years else None
    max_year = max(years) if years else None
    return FiltersOut(
        sports=sports,
        team_or_individual_values=toi,
        min_year=min_year,
        max_year=max_year,
    )


@app.get("/search", response_model=List[DynastyOut])
def search_dynasties(
    query: str = Query(..., description="Natural-language description of the dynasty"),
    sport: Optional[str] = None,
    team_or_individual: Optional[str] = Query(
        None, alias="type", description="Team or Individual"
    ),
    start_year_min: Optional[int] = None,
    start_year_max: Optional[int] = None,
    limit: int = 10,
):
    """
    Perform semantic search over dynasties, with optional filters.
    """
    rewritten_query = _rewrite_query_with_claude(query)
    # Filter corpus indices according to filters
    filtered_indices = []
    filtered_texts = []
    for row_idx, dynasty_id in enumerate(emb_index_to_dynasty_id):
        d = next(d for d in dynasties if d.id == dynasty_id)
        if sport and d.sport != sport:
            continue
        if team_or_individual and d.team_or_individual != team_or_individual:
            continue
        if start_year_min is not None and (d.start_year or 0) < start_year_min:
            continue
        if start_year_max is not None and (d.start_year or 9999) > start_year_max:
            continue
        filtered_indices.append(row_idx)
        filtered_texts.append(d.summary or d.name)

    if not filtered_indices:
        return []

    corpus_embs = emb_matrix[filtered_indices]
    ranked_local = semantic_search(rewritten_query, filtered_texts, corpus_embs, top_k=limit)

    # Map back to dynasties, with simple string-based boosting
    lowered_query = query.lower()
    results_with_score: List[tuple[float, Dynasty]] = []

    for rank, local_idx in enumerate(ranked_local):
        row_idx = filtered_indices[local_idx]
        dynasty_id = emb_index_to_dynasty_id[row_idx]
        d = next(d for d in dynasties if d.id == dynasty_id)

        score = float(len(ranked_local) - rank)  # base on rank

        text_to_check = (d.summary or d.name or "").lower()
        name_lower = (d.name or "").lower()

        # Strong boost if query appears in name; smaller boost if in summary text.
        if lowered_query and lowered_query in name_lower:
            score += 10.0
        elif lowered_query and lowered_query in text_to_check:
            score += 3.0

        results_with_score.append((score, d))

    # Sort by boosted score descending
    results_with_score.sort(key=lambda x: -x[0])

    def _raw(d: Dynasty, *keys: str) -> Optional[str]:
        for k in keys:
            for rk, rv in d.raw_row.items():
                if rk.lower().strip() == k.lower():
                    if rv is not None and str(rv) != "nan" and not (isinstance(rv, float) and rv != rv):
                        return str(rv)
        return None

    final: List[DynastyOut] = []
    for score, d in results_with_score[:limit]:
        final.append(
            DynastyOut(
                id=d.id,
                name=d.name,
                sport=d.sport,
                team_or_individual=d.team_or_individual,
                start_year=d.start_year,
                end_year=d.end_year,
                summary=d.summary,
                championships=_raw(d, "# of Championships Won"),
                years_won=_raw(d, "Years Won"),
                top_players=_raw(d, "Top Players"),
                head_coach=_raw(d, "Head Coach"),
                owner=_raw(d, "Owner"),
                notable_characteristics=_raw(d, "Notable Characteristics"),
            )
        )

    return final


class AISummaryOut(BaseModel):
    summary: str
    links: List[str]


CACHE_PATH = pathlib.Path(__file__).resolve().parent.parent / "ai_summary_cache.json"


def _load_cache() -> Dict[str, dict]:
    if CACHE_PATH.exists():
        try:
            return json.loads(CACHE_PATH.read_text())
        except Exception:
            return {}
    return {}


def _save_cache(cache: Dict[str, dict]):
    CACHE_PATH.write_text(json.dumps(cache, indent=2))


@app.get("/dynasty/{dynasty_id}/ai-summary", response_model=AISummaryOut)
def get_ai_summary(dynasty_id: int):
    """Generate an AI summary with relevant links for a dynasty."""
    d = next((d for d in dynasties if d.id == dynasty_id), None)
    if d is None:
        raise HTTPException(status_code=404, detail="Dynasty not found")

    # Check cache first
    cache = _load_cache()
    cache_key = str(dynasty_id)
    if cache_key in cache:
        return AISummaryOut(**cache[cache_key])

    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise HTTPException(status_code=500, detail="ANTHROPIC_API_KEY not set")

    # Build context from all available data
    parts = [f"Name: {d.name}"]
    if d.sport:
        parts.append(f"Sport/League: {d.sport}")
    if d.team_or_individual:
        parts.append(f"Type: {d.team_or_individual}")
    if d.start_year or d.end_year:
        parts.append(f"Dynasty period: {d.start_year or '?'}–{d.end_year or '?'}")
    for key, val in d.raw_row.items():
        if val is not None and str(val) != "nan" and not (isinstance(val, float) and val != val):
            if key not in ("League", "Type", "Team", "Individual Athlete",
                           "Dynasty Period (Start Season)", "Dynasty Period (End Season)"):
                parts.append(f"{key}: {val}")

    context = "\n".join(parts)

    client = Anthropic(api_key=api_key)
    msg = client.messages.create(
        model=os.getenv("CLAUDE_MODEL", "claude-sonnet-4-6"),
        max_tokens=500,
        temperature=0.3,
        system=(
            "You are a knowledgeable sports historian. Given data about a sports dynasty, "
            "write an engaging 3-4 sentence summary covering what made them special, their legacy, "
            "and cultural impact. Then provide 3-5 relevant URLs where the user can learn more "
            "(Wikipedia, ESPN, official team sites, sports reference sites, etc.).\n\n"
            "Format your response EXACTLY as:\n"
            "SUMMARY: <your summary text>\n"
            "LINKS:\n"
            "- <url 1>\n"
            "- <url 2>\n"
            "- <url 3>"
        ),
        messages=[{"role": "user", "content": context}],
    )

    text = " ".join(
        p.text for p in msg.content if getattr(p, "type", None) == "text"
    ).strip()

    # Parse response
    summary_text = text
    links: List[str] = []

    if "LINKS:" in text:
        summary_part, links_part = text.split("LINKS:", 1)
        summary_text = summary_part.replace("SUMMARY:", "").strip()
        for line in links_part.strip().splitlines():
            line = line.strip().lstrip("- ").strip()
            if line.startswith("http"):
                links.append(line)

    result = AISummaryOut(summary=summary_text, links=links)

    # Save to cache
    cache[cache_key] = result.model_dump()
    _save_cache(cache)

    return result

