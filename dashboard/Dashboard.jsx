import { useState, useEffect, useCallback } from "react";
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from "recharts";

const API = "http://localhost:5050/api";

const DEMO_DATA = Array.from({ length: 40 }, (_, i) => ({
  iteration: i + 1,
  policy_loss: Math.max(0.05, 2.8 * Math.exp(-i * 0.09) + (Math.random() - 0.5) * 0.12),
  value_loss:  Math.max(0.02, 0.85 * Math.exp(-i * 0.06) + (Math.random() - 0.5) * 0.04),
  elo_delta:   Math.min(200, i * 5.2 + (Math.random() - 0.5) * 18),
  win_rate:    Math.min(0.72, 0.38 + i * 0.009 + (Math.random() - 0.5) * 0.04),
  total_games: (i + 1) * 25,
  buffer_size: Math.min(500000, (i + 1) * 25 * 48),
}));

function StatCard({ label, value, unit = "", color = "var(--color-text-primary)" }) {
  return (
    <div style={{ padding: "16px 20px", background: "var(--color-background-secondary)", borderRadius: "var(--border-radius-lg)", border: "1px solid var(--color-border-tertiary)", minWidth: 130 }}>
      <div style={{ fontSize: 12, color: "var(--color-text-secondary)", marginBottom: 4 }}>{label}</div>
      <div style={{ fontSize: 24, fontWeight: 500, color }}>{value}<span style={{ fontSize: 13, fontWeight: 400, marginLeft: 3, color: "var(--color-text-secondary)" }}>{unit}</span></div>
    </div>
  );
}

function MetricChart({ data, lines, title }) {
  return (
    <div style={{ background: "var(--color-background-secondary)", borderRadius: "var(--border-radius-lg)", border: "1px solid var(--color-border-tertiary)", padding: "16px 20px 8px" }}>
      <div style={{ fontSize: 14, fontWeight: 500, marginBottom: 12, color: "var(--color-text-primary)" }}>{title}</div>
      <ResponsiveContainer width="100%" height={180}>
        <LineChart data={data} margin={{ top: 2, right: 12, left: -20, bottom: 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="var(--color-border-tertiary)" />
          <XAxis dataKey="iteration" tick={{ fontSize: 11, fill: "var(--color-text-secondary)" }} />
          <YAxis tick={{ fontSize: 11, fill: "var(--color-text-secondary)" }} />
          <Tooltip
            contentStyle={{ background: "var(--color-background-primary)", border: "1px solid var(--color-border-secondary)", borderRadius: 8, fontSize: 12 }}
            labelStyle={{ color: "var(--color-text-primary)" }}
          />
          <Legend wrapperStyle={{ fontSize: 12 }} />
          {lines.map(({ key, color, name }) => (
            <Line key={key} type="monotone" dataKey={key} stroke={color} strokeWidth={1.5} dot={false} name={name || key} />
          ))}
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

export default function Dashboard() {
  const [data, setData]     = useState(DEMO_DATA);
  const [status, setStatus] = useState({ iteration: 40, total_games: 1000, buffer_size: 48000, running: false });
  const [liveMode, setLiveMode] = useState(false);
  const [error, setError] = useState(null);

  const fetchData = useCallback(async () => {
    try {
      const [metricsRes, statusRes] = await Promise.all([
        fetch(`${API}/metrics`),
        fetch(`${API}/status`),
      ]);
      if (!metricsRes.ok) throw new Error("API not available");
      const metrics = await metricsRes.json();
      const stat    = await statusRes.json();

      // Merge series by iteration
      const byIter = {};
      for (const [key, points] of Object.entries(metrics)) {
        for (const { x, y } of points) {
          if (!byIter[x]) byIter[x] = { iteration: x };
          byIter[x][key] = y;
        }
      }
      const merged = Object.values(byIter).sort((a, b) => a.iteration - b.iteration);
      if (merged.length > 0) setData(merged);
      setStatus(stat);
      setError(null);
    } catch {
      setError("Training server not running — showing demo data");
    }
  }, []);

  useEffect(() => {
    if (liveMode) {
      fetchData();
      const id = setInterval(fetchData, 5000);
      return () => clearInterval(id);
    }
  }, [liveMode, fetchData]);

  const latest = data[data.length - 1] || {};

  return (
    <div style={{ padding: "20px 24px", fontFamily: "var(--font-sans)" }}>
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: 20 }}>
        <div>
          <h2 style={{ fontSize: 18, fontWeight: 500, margin: 0, color: "var(--color-text-primary)" }}>Sophia RL training</h2>
          <div style={{ fontSize: 12, color: "var(--color-text-secondary)", marginTop: 2 }}>Reinforcement learning dashboard</div>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
          {error && <span style={{ fontSize: 11, color: "var(--color-text-warning)", background: "var(--color-background-warning)", padding: "3px 8px", borderRadius: 6 }}>{error}</span>}
          <button
            onClick={() => setLiveMode(l => !l)}
            style={{
              padding: "6px 14px", borderRadius: 8, border: "1px solid var(--color-border-secondary)",
              background: liveMode ? "var(--color-background-info)" : "var(--color-background-secondary)",
              color: liveMode ? "var(--color-text-info)" : "var(--color-text-primary)",
              cursor: "pointer", fontSize: 13, fontWeight: 500
            }}
          >
            {liveMode ? "● live" : "connect live"}
          </button>
        </div>
      </div>

      {/* Stat cards */}
      <div style={{ display: "flex", gap: 12, flexWrap: "wrap", marginBottom: 20 }}>
        <StatCard label="Iteration"    value={status.iteration}                          />
        <StatCard label="Total games"  value={(status.total_games || 0).toLocaleString()} />
        <StatCard label="Buffer size"  value={((status.buffer_size || 0) / 1000).toFixed(0)} unit="k" />
        <StatCard label="Policy loss"  value={(latest.policy_loss || 0).toFixed(4)}       color="var(--color-text-info)" />
        <StatCard label="Value loss"   value={(latest.value_loss  || 0).toFixed(4)}       color="var(--color-text-warning)" />
        <StatCard label="Elo delta"    value={`${(latest.elo_delta || 0) >= 0 ? "+" : ""}${(latest.elo_delta || 0).toFixed(0)}`} color="var(--color-text-success)" unit="pts" />
        <StatCard label="Win rate"     value={`${((latest.win_rate || 0) * 100).toFixed(1)}`} unit="%" />
      </div>

      {/* Charts */}
      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12, marginBottom: 12 }}>
        <MetricChart
          data={data}
          title="Training loss"
          lines={[
            { key: "policy_loss", color: "#378ADD", name: "Policy" },
            { key: "value_loss",  color: "#EF9F27", name: "Value" },
          ]}
        />
        <MetricChart
          data={data}
          title="ELO progress"
          lines={[
            { key: "elo_delta", color: "#1D9E75", name: "Δ ELO vs prev checkpoint" },
          ]}
        />
      </div>
      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
        <MetricChart
          data={data}
          title="Win rate vs base model"
          lines={[
            { key: "win_rate", color: "#7F77DD", name: "Win rate" },
          ]}
        />
        <MetricChart
          data={data}
          title="Buffer growth"
          lines={[
            { key: "buffer_size", color: "#D85A30", name: "Positions in buffer" },
          ]}
        />
      </div>

      <div style={{ marginTop: 16, fontSize: 11, color: "var(--color-text-tertiary)" }}>
        Start <code>python dashboard/dashboard_server.py</code> and click "connect live" to stream real training metrics.
        Demo data shown when server is offline.
      </div>
    </div>
  );
}
