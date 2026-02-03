"use client";

import { useEffect, useState } from "react";

const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8001";

type RecoResponse = {
  user_id: number;
  recommendations: number[];
  scores: number[];
  explanations?: string[][];
};

type PopularResponse = {
  recommendations: number[];
  scores: number[];
};

type MetricsResponse = {
  precision_at_10?: number | null;
  recall_at_10?: number | null;
  n_users?: number | null;
  n_items?: number | null;
  n_interactions?: number | null;
};

export default function Home() {
  const [userId, setUserId] = useState("12345");
  const [k, setK] = useState("10");
  const [data, setData] = useState<RecoResponse | null>(null);
  const [popular, setPopular] = useState<PopularResponse | null>(null);
  const [metrics, setMetrics] = useState<MetricsResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    const loadMetrics = async () => {
      try {
        const res = await fetch(`${API_URL}/metrics`);
        if (!res.ok) return;
        const json = (await res.json()) as MetricsResponse;
        setMetrics(json);
      } catch {
        setMetrics(null);
      }
    };
    loadMetrics();
  }, []);

  const fetchRecommendations = async () => {
    setError(null);
    setLoading(true);
    setData(null);
    try {
      const res = await fetch(`${API_URL}/recommend/user`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          user_id: Number(userId),
          k: Number(k),
          filter_seen: true,
          include_features: true,
          max_features: 5,
        }),
      });
      if (!res.ok) {
        throw new Error(`API error ${res.status}`);
      }
      const json = (await res.json()) as RecoResponse;
      setData(json);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Unknown error");
    } finally {
      setLoading(false);
    }
  };

  const fetchPopular = async () => {
    setError(null);
    setLoading(true);
    setPopular(null);
    try {
      const res = await fetch(`${API_URL}/popular?k=${Number(k)}`);
      if (!res.ok) {
        throw new Error(`API error ${res.status}`);
      }
      const json = (await res.json()) as PopularResponse;
      setPopular(json);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Unknown error");
    } finally {
      setLoading(false);
    }
  };

  return (
    <main className="page">
      <section className="card">
        <h1>Reco Engine — RetailRocket</h1>
        <p className="subtitle">
          Démo simple d’un moteur de recommandation hybride (LightFM + item features).
        </p>

        <div className="form">
          <label>
            Visitor ID
            <input
              value={userId}
              onChange={(e) => setUserId(e.target.value)}
              placeholder="ex: 12345"
            />
          </label>
          <label>
            K
            <input
              value={k}
              onChange={(e) => setK(e.target.value)}
              placeholder="10"
            />
          </label>
        </div>

        <div className="actions">
          <button onClick={fetchRecommendations} disabled={loading}>
            Recommander
          </button>
          <button onClick={fetchPopular} className="secondary" disabled={loading}>
            Populaire (cold start)
          </button>
        </div>

        {error && <p className="error">{error}</p>}

        {data && (
          <div className="result">
            <h2>Recommendations pour {data.user_id}</h2>
            <ul>
              {data.recommendations.map((itemId, idx) => (
                <li key={`${itemId}-${idx}`}>
                  <div className="item">
                    <span className="item-title">Item {itemId}</span>
                    {data.explanations?.[idx]?.length ? (
                      <span className="item-features">
                        {data.explanations[idx].join(" · ")}
                      </span>
                    ) : null}
                  </div>
                  <span className="score">{data.scores[idx].toFixed(4)}</span>
                </li>
              ))}
            </ul>
          </div>
        )}

        {popular && (
          <div className="result">
            <h2>Top populaires</h2>
            <ul>
              {popular.recommendations.map((itemId, idx) => (
                <li key={`${itemId}-${idx}`}>
                  <span>Item {itemId}</span>
                  <span className="score">{popular.scores[idx].toFixed(2)}</span>
                </li>
              ))}
            </ul>
          </div>
        )}

        {metrics && (
          <div className="result">
            <h2>Offline metrics</h2>
            <div className="metrics-grid">
              <div>
                <span>Precision@10</span>
                <strong>
                  {metrics.precision_at_10?.toFixed(4) ?? "—"}
                </strong>
              </div>
              <div>
                <span>Recall@10</span>
                <strong>{metrics.recall_at_10?.toFixed(4) ?? "—"}</strong>
              </div>
              <div>
                <span>Users</span>
                <strong>{metrics.n_users ?? "—"}</strong>
              </div>
              <div>
                <span>Items</span>
                <strong>{metrics.n_items ?? "—"}</strong>
              </div>
              <div>
                <span>Interactions</span>
                <strong>{metrics.n_interactions ?? "—"}</strong>
              </div>
            </div>
          </div>
        )}
      </section>
    </main>
  );
}
