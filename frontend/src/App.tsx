import React, { useEffect, useState } from "react";

type Filters = {
  sports: string[];
  team_or_individual_values: string[];
  min_year: number | null;
  max_year: number | null;
};

type Dynasty = {
  id: number;
  name: string;
  sport: string | null;
  team_or_individual: string | null;
  start_year: number | null;
  end_year: number | null;
  summary: string | null;
  championships: string | null;
  years_won: string | null;
  top_players: string | null;
  head_coach: string | null;
  owner: string | null;
  notable_characteristics: string | null;
};

type AISummary = {
  summary: string;
  links: string[];
};

const API_BASE = "http://127.0.0.1:8000";

export const App: React.FC = () => {
  const [filters, setFilters] = useState<Filters | null>(null);
  const [query, setQuery] = useState("");
  const [sport, setSport] = useState("");
  const [type, setType] = useState("");
  const [startYearMin, setStartYearMin] = useState<number | "">("");
  const [startYearMax, setStartYearMax] = useState<number | "">("");
  const [results, setResults] = useState<Dynasty[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [expandedId, setExpandedId] = useState<number | null>(null);
  const [aiSummaries, setAiSummaries] = useState<Record<number, AISummary>>({});
  const [aiLoading, setAiLoading] = useState<Record<number, boolean>>({});

  useEffect(() => {
    fetch(`${API_BASE}/filters`)
      .then((r) => r.json())
      .then((data: Filters) => setFilters(data))
      .catch(() => setError("Failed to load filters"));
  }, []);

  const performSearch = async () => {
    if (!query.trim()) return;
    setLoading(true);
    setError(null);

    const params = new URLSearchParams({ query });
    if (sport) params.set("sport", sport);
    if (type) params.set("type", type);
    if (startYearMin !== "") params.set("start_year_min", String(startYearMin));
    if (startYearMax !== "") params.set("start_year_max", String(startYearMax));

    try {
      const res = await fetch(`${API_BASE}/search?` + params.toString());
      const data = await res.json();
      setResults(data);
    } catch (e) {
      setError("Search failed");
    } finally {
      setLoading(false);
    }
  };

  const fetchAISummary = async (dynastyId: number) => {
    if (aiSummaries[dynastyId] || aiLoading[dynastyId]) return;
    setAiLoading((prev) => ({ ...prev, [dynastyId]: true }));
    try {
      const res = await fetch(`${API_BASE}/dynasty/${dynastyId}/ai-summary`);
      const data: AISummary = await res.json();
      setAiSummaries((prev) => ({ ...prev, [dynastyId]: data }));
    } catch {
      // silently fail
    } finally {
      setAiLoading((prev) => ({ ...prev, [dynastyId]: false }));
    }
  };

  const handleCardClick = (dynastyId: number) => {
    const newExpandedId = expandedId === dynastyId ? null : dynastyId;
    setExpandedId(newExpandedId);
    if (newExpandedId !== null) {
      fetchAISummary(dynastyId);
    }
  };

  const onSubmit: React.FormEventHandler = (e) => {
    e.preventDefault();
    performSearch();
  };

  return (
    <div className="page-root">
      <header className="page-header">
        <div>
          <h1 className="title">Sports Dynasties Explorer</h1>
          <p className="subtitle">
            Search legendary runs across sports using natural language and smart
            filters.
          </p>
        </div>
      </header>

      <main className="page-main">
        <form onSubmit={onSubmit} className="search-card">
          <label className="field-label">Natural language search</label>
          <div className="search-row">
            <input
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="e.g. NBA team that dominated the 1990s with a legendary shooting guard"
              className="search-input"
            />
            <button type="submit" disabled={loading} className="primary-button">
              {loading ? "Searching..." : "Search"}
            </button>
          </div>

          <div className="filters-grid">
            <div className="field">
              <label className="field-label">Sport</label>
              <select
                value={sport}
                onChange={(e) => setSport(e.target.value)}
                className="select-input"
              >
                <option value="">All</option>
                {filters?.sports.map((s) => (
                  <option key={s} value={s}>
                    {s}
                  </option>
                ))}
              </select>
            </div>

            <div className="field">
              <label className="field-label">Type</label>
              <select
                value={type}
                onChange={(e) => setType(e.target.value)}
                className="select-input"
              >
                <option value="">All</option>
                {filters?.team_or_individual_values.map((t) => (
                  <option key={t} value={t}>
                    {t}
                  </option>
                ))}
              </select>
            </div>

            <div className="field">
              <label className="field-label">Start year (min)</label>
              <input
                type="number"
                value={startYearMin}
                onChange={(e) =>
                  setStartYearMin(
                    e.target.value ? Number(e.target.value) : ""
                  )
                }
                className="select-input"
              />
            </div>

            <div className="field">
              <label className="field-label">Start year (max)</label>
              <input
                type="number"
                value={startYearMax}
                onChange={(e) =>
                  setStartYearMax(
                    e.target.value ? Number(e.target.value) : ""
                  )
                }
                className="select-input"
              />
            </div>
          </div>
        </form>

        <section className="results-section">
          {error && <div className="error-banner">{error}</div>}
          {!loading && !results.length && query && !error && (
            <p className="empty-state">No dynasties matched your search.</p>
          )}

          {results.map((d) => {
            const isExpanded = expandedId === d.id;
            const details: { label: string; value: string }[] = [];
            if (d.championships) details.push({ label: "Championships", value: d.championships });
            if (d.years_won) details.push({ label: "Years Won", value: d.years_won });
            if (d.top_players) details.push({ label: "Top Players", value: d.top_players });
            if (d.head_coach) details.push({ label: "Head Coach", value: d.head_coach });
            if (d.owner) details.push({ label: "Owner", value: d.owner });
            if (d.notable_characteristics) details.push({ label: "Notable Characteristics", value: d.notable_characteristics });

            return (
              <article
                key={d.id}
                className={`result-card clickable ${isExpanded ? "expanded" : ""}`}
                onClick={() => handleCardClick(d.id)}
              >
                <div className="result-header">
                  <h2 className="result-title">{d.name}</h2>
                  <div className="result-chips">
                    {d.sport && <span className="chip">{d.sport}</span>}
                    {d.team_or_individual && (
                      <span className="chip">{d.team_or_individual}</span>
                    )}
                    {(d.start_year || d.end_year) && (
                      <span className="chip">
                        {d.start_year ?? "?"}–{d.end_year ?? "?"}
                      </span>
                    )}
                    {details.length > 0 && (
                      <span className="expand-arrow">{isExpanded ? "▲" : "▼"}</span>
                    )}
                  </div>
                </div>
                {d.summary && <p className="result-summary">{d.summary}</p>}
                {isExpanded && (
                  <>
                    {details.length > 0 && (
                      <div className="result-details">
                        {details.map((detail) => (
                          <div key={detail.label} className="detail-row">
                            <span className="detail-label">{detail.label}</span>
                            <span className="detail-value">{detail.value}</span>
                          </div>
                        ))}
                      </div>
                    )}
                    <div className="ai-summary-section">
                      <div className="ai-summary-header">AI Summary powered by Claude</div>
                      {aiLoading[d.id] && (
                        <p className="ai-loading">Generating summary...</p>
                      )}
                      {aiSummaries[d.id] && (
                        <>
                          <p className="ai-summary-text">{aiSummaries[d.id].summary}</p>
                          {aiSummaries[d.id].links.length > 0 && (
                            <div className="ai-links">
                              <span className="ai-links-label">Learn more:</span>
                              {aiSummaries[d.id].links.map((link, i) => (
                                <a
                                  key={i}
                                  href={link}
                                  target="_blank"
                                  rel="noopener noreferrer"
                                  className="ai-link"
                                  onClick={(e) => e.stopPropagation()}
                                >
                                  {new URL(link).hostname.replace("www.", "")}
                                </a>
                              ))}
                            </div>
                          )}
                        </>
                      )}
                    </div>
                  </>
                )}
              </article>
            );
          })}
        </section>
      </main>
    </div>
  );
};

