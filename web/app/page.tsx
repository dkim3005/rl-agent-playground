"use client";

import { useState, useRef, useCallback, useEffect } from "react";

// ── Types ─────────────────────────────────────────────────────────────────────

interface EpisodeMetric {
  episode: number;
  reward: number;
  epsilon: number;
  loss: number;
}

interface TrainingStatus {
  done: boolean;
  episode: number;
  best_reward: number;
}

type AppStatus = "idle" | "training" | "done" | "error";

// ── SVG Chart ─────────────────────────────────────────────────────────────────

const PAD = { top: 20, right: 24, bottom: 36, left: 52 };

function toPoints(
  data: number[],
  min: number,
  max: number,
  W: number,
  H: number
): string {
  if (data.length < 2) return "";
  const range = max - min || 1;
  return data
    .map((v, i) => {
      const x = PAD.left + (i / (data.length - 1)) * (W - PAD.left - PAD.right);
      const y =
        PAD.top +
        (1 - (v - min) / range) * (H - PAD.top - PAD.bottom);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
}

function GridLines({
  W,
  H,
  minVal,
  maxVal,
  tickCount = 5,
  color = "rgba(96,165,250,0.08)",
  labelColor = "#4a6070",
}: {
  W: number;
  H: number;
  minVal: number;
  maxVal: number;
  tickCount?: number;
  color?: string;
  labelColor?: string;
}) {
  const innerH = H - PAD.top - PAD.bottom;
  const innerW = W - PAD.left - PAD.right;
  const ticks = Array.from({ length: tickCount }, (_, i) => i / (tickCount - 1));

  return (
    <g>
      {ticks.map((t) => {
        const y = PAD.top + (1 - t) * innerH;
        const val = minVal + t * (maxVal - minVal);
        return (
          <g key={t}>
            <line
              x1={PAD.left}
              y1={y}
              x2={PAD.left + innerW}
              y2={y}
              stroke={color}
              strokeWidth={1}
            />
            <text
              x={PAD.left - 6}
              y={y + 4}
              fill={labelColor}
              fontSize={9}
              textAnchor="end"
              fontFamily="IBM Plex Mono, monospace"
            >
              {val.toFixed(0)}
            </text>
          </g>
        );
      })}
    </g>
  );
}

function RewardChart({ data }: { data: EpisodeMetric[] }) {
  const svgRef = useRef<SVGSVGElement>(null);
  const [dims, setDims] = useState({ W: 800, H: 300 });

  useEffect(() => {
    const el = svgRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      const e = entries[0];
      if (e) setDims({ W: e.contentRect.width, H: 300 });
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const { W, H } = dims;
  const rewards = data.map((d) => d.reward);
  const epsilons = data.map((d) => d.epsilon);

  const rMin = Math.min(0, ...rewards);
  const rMax = Math.max(10, ...rewards);
  const eMin = 0;
  const eMax = 1;

  const rewardPts = toPoints(rewards, rMin, rMax, W, H);
  const epsilonPts = toPoints(epsilons, eMin, eMax, W, H);

  // x-axis episode ticks
  const innerW = W - PAD.left - PAD.right;
  const xTicks = 6;
  const xTickVals = Array.from({ length: xTicks }, (_, i) =>
    Math.round((i / (xTicks - 1)) * Math.max(1, data.length - 1))
  );

  if (data.length === 0) {
    return (
      <div className="chart-empty">
        AWAITING TRAINING DATA
      </div>
    );
  }

  return (
    <svg
      ref={svgRef}
      className="chart-svg"
      height={H}
      viewBox={`0 0 ${W} ${H}`}
      preserveAspectRatio="none"
    >
      {/* Grid for rewards (left axis) */}
      <GridLines W={W} H={H} minVal={rMin} maxVal={rMax} tickCount={6} />

      {/* X-axis ticks */}
      {xTickVals.map((ep) => {
        const x =
          data.length <= 1
            ? PAD.left
            : PAD.left + (ep / (data.length - 1)) * innerW;
        return (
          <g key={ep}>
            <line
              x1={x}
              y1={H - PAD.bottom}
              x2={x}
              y2={H - PAD.bottom + 4}
              stroke="rgba(96,165,250,0.25)"
              strokeWidth={1}
            />
            <text
              x={x}
              y={H - PAD.bottom + 14}
              fill="#4a6070"
              fontSize={9}
              textAnchor="middle"
              fontFamily="IBM Plex Mono, monospace"
            >
              {ep + 1}
            </text>
          </g>
        );
      })}

      {/* Axis label */}
      <text
        x={PAD.left + innerW / 2}
        y={H - 2}
        fill="#4a6070"
        fontSize={9}
        textAnchor="middle"
        fontFamily="IBM Plex Mono, monospace"
      >
        EPISODE
      </text>

      {/* Epsilon polyline (amber, semi-transparent) */}
      {epsilonPts && (
        <polyline
          points={epsilonPts}
          fill="none"
          stroke="#fbbf24"
          strokeWidth={1.5}
          strokeOpacity={0.65}
          strokeDasharray="4 3"
        />
      )}

      {/* Reward polyline (cyan) */}
      {rewardPts && (
        <>
          {/* Subtle fill under reward line */}
          <defs>
            <linearGradient id="rFill" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#38bdf8" stopOpacity="0.14" />
              <stop offset="100%" stopColor="#38bdf8" stopOpacity="0" />
            </linearGradient>
          </defs>
          <polyline
            points={rewardPts + ` ${PAD.left + innerW},${H - PAD.bottom} ${PAD.left},${H - PAD.bottom}`}
            fill="url(#rFill)"
            stroke="none"
          />
          <polyline
            points={rewardPts}
            fill="none"
            stroke="#38bdf8"
            strokeWidth={2}
            strokeLinejoin="round"
            strokeLinecap="round"
          />
        </>
      )}

      {/* Latest data-point dot */}
      {data.length > 0 && (() => {
        const last = data[data.length - 1];
        const range = rMax - rMin || 1;
        const x =
          data.length <= 1
            ? PAD.left
            : PAD.left + ((data.length - 1) / (data.length - 1)) * innerW;
        const y =
          PAD.top + (1 - (last.reward - rMin) / range) * (H - PAD.top - PAD.bottom);
        return (
          <circle cx={x} cy={y} r={4} fill="#38bdf8" opacity={0.9} />
        );
      })()}
    </svg>
  );
}

// ── Main Page ─────────────────────────────────────────────────────────────────

export default function Home() {
  // Config state
  const [env, setEnv] = useState("CartPole-v1");
  const [episodes, setEpisodes] = useState(300);
  const [hidden, setHidden] = useState(128);
  const [lr, setLr] = useState("0.001");

  // Runtime state
  const [status, setStatus] = useState<AppStatus>("idle");
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [metrics, setMetrics] = useState<EpisodeMetric[]>([]);
  const [currentEp, setCurrentEp] = useState(0);
  const [bestReward, setBestReward] = useState(0);
  const [currentEpsilon, setCurrentEpsilon] = useState(1.0);
  const [errorMsg, setErrorMsg] = useState("");

  const wsRef = useRef<WebSocket | null>(null);
  const stopRequestedRef = useRef(false);

  // Cleanup WebSocket on unmount
  useEffect(() => {
    return () => {
      wsRef.current?.close();
    };
  }, []);

  const connectWs = useCallback((sid: string) => {
    const proto = window.location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${window.location.host}/ws/train/${sid}`);
    wsRef.current = ws;

    ws.onmessage = (evt) => {
      try {
        const msg: EpisodeMetric = JSON.parse(evt.data);
        setMetrics((prev) => [...prev, msg]);
        setCurrentEp(msg.episode);
        setCurrentEpsilon(msg.epsilon);
        setBestReward((prev) => Math.max(prev, msg.reward));
      } catch {
        // ignore malformed
      }
    };

    ws.onclose = () => {
      if (!stopRequestedRef.current) {
        setStatus("done");
      }
    };

    ws.onerror = () => {
      setStatus("error");
      setErrorMsg("WebSocket connection failed");
    };
  }, []);

  const handleStart = useCallback(async () => {
    stopRequestedRef.current = false;
    setMetrics([]);
    setCurrentEp(0);
    setBestReward(0);
    setCurrentEpsilon(1.0);
    setErrorMsg("");
    setStatus("training");

    try {
      const params = new URLSearchParams({
        episodes: String(episodes),
        lr,
        hidden: String(hidden),
        env,
      });
      const res = await fetch(`/api/train/start?${params}`, {
        method: "POST",
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      const sid: string = data.session_id;
      setSessionId(sid);
      connectWs(sid);
    } catch (err) {
      setStatus("error");
      setErrorMsg(err instanceof Error ? err.message : "Failed to start");
    }
  }, [env, episodes, hidden, lr, connectWs]);

  const handleStop = useCallback(async () => {
    stopRequestedRef.current = true;
    wsRef.current?.close();
    if (sessionId) {
      try {
        await fetch(`/api/train/${sessionId}/stop`, { method: "POST" });
      } catch {
        // best-effort
      }
    }
    setStatus("idle");
  }, [sessionId]);

  const isTraining = status === "training";

  return (
    <>
      {/* ── Header ── */}
      <header className="app-header">
        <div className="app-header-title">
          <div>
            <div className="eyebrow">Anthropic · Deep RL</div>
            <h1>RL Agent Playground</h1>
          </div>
        </div>
        <div className="header-badge">
          DQN · CartPole · Real-time
        </div>
      </header>

      <main className="app-shell">
        <div className="workspace">
          {/* ── Control Panel ── */}
          <aside className="panel">
            <div className="panel-head">
              <h2>Control Panel</h2>
              <span
                className={`status-badge ${status}`}
              >
                <span className={`pulse-dot ${isTraining ? "active" : ""}`} />
                {status.toUpperCase()}
              </span>
            </div>
            <div className="panel-body">
              <div className="ctrl-stack">
                {/* Environment */}
                <div className="ctrl-row">
                  <label htmlFor="env-select">Environment</label>
                  <select
                    id="env-select"
                    className="ctrl-select"
                    value={env}
                    onChange={(e) => setEnv(e.target.value)}
                    disabled={isTraining}
                  >
                    <option value="CartPole-v1">CartPole-v1</option>
                    <option value="Acrobot-v1">Acrobot-v1</option>
                  </select>
                </div>

                {/* Episodes */}
                <div className="ctrl-row">
                  <label htmlFor="ep-range">Episodes</label>
                  <div className="ctrl-range-row">
                    <input
                      id="ep-range"
                      type="range"
                      min={100}
                      max={500}
                      step={50}
                      value={episodes}
                      onChange={(e) => setEpisodes(Number(e.target.value))}
                      disabled={isTraining}
                      className="ctrl-range"
                    />
                    <span className="ctrl-range-val">{episodes}</span>
                  </div>
                </div>

                {/* Hidden size */}
                <div className="ctrl-row">
                  <label htmlFor="hidden-select">Hidden Size</label>
                  <select
                    id="hidden-select"
                    className="ctrl-select"
                    value={hidden}
                    onChange={(e) => setHidden(Number(e.target.value))}
                    disabled={isTraining}
                  >
                    <option value={64}>64</option>
                    <option value={128}>128</option>
                    <option value={256}>256</option>
                  </select>
                </div>

                {/* Learning Rate */}
                <div className="ctrl-row">
                  <label htmlFor="lr-select">Learning Rate</label>
                  <select
                    id="lr-select"
                    className="ctrl-select"
                    value={lr}
                    onChange={(e) => setLr(e.target.value)}
                    disabled={isTraining}
                  >
                    <option value="0.0001">0.0001</option>
                    <option value="0.001">0.001</option>
                    <option value="0.01">0.01</option>
                  </select>
                </div>

                <div className="divider" />

                {/* Buttons */}
                <div className="btn-row">
                  <button
                    className="btn btn-primary"
                    onClick={handleStart}
                    disabled={isTraining}
                  >
                    {isTraining ? "Training…" : "Start"}
                  </button>
                  <button
                    className="btn btn-danger"
                    onClick={handleStop}
                    disabled={!isTraining}
                  >
                    Stop
                  </button>
                </div>

                {/* Error */}
                {status === "error" && (
                  <div
                    style={{
                      fontSize: 11,
                      color: "var(--red)",
                      marginTop: 4,
                      lineHeight: 1.5,
                    }}
                  >
                    ERROR: {errorMsg}
                  </div>
                )}

                <div className="divider" />

                {/* Session info */}
                {sessionId && (
                  <div style={{ fontSize: 10, color: "var(--muted)", wordBreak: "break-all" }}>
                    <span style={{ color: "var(--cyan)" }}>SESSION</span>
                    <br />
                    {sessionId}
                  </div>
                )}
              </div>
            </div>
          </aside>

          {/* ── Live Chart ── */}
          <section className="panel" style={{ display: "flex", flexDirection: "column" }}>
            <div className="panel-head">
              <h2>Live Training — {env}</h2>
              {isTraining && (
                <span style={{ fontSize: 11, color: "var(--green)" }}>
                  <span className="pulse-dot active" style={{ display: "inline-block", marginRight: 6 }} />
                  STREAMING
                </span>
              )}
            </div>

            <div className="panel-body" style={{ flex: 1 }}>
              {/* Metric strip */}
              <div className="metric-strip">
                <div className="metric-card">
                  <div className="label">Episode</div>
                  <span className="value cyan">
                    {currentEp > 0 ? currentEp : "—"}
                  </span>
                </div>
                <div className="metric-card">
                  <div className="label">Best Reward</div>
                  <span className="value green">
                    {bestReward > 0 ? bestReward.toFixed(0) : "—"}
                  </span>
                </div>
                <div className="metric-card">
                  <div className="label">Epsilon</div>
                  <span className="value amber">
                    {currentEpsilon < 1 ? currentEpsilon.toFixed(3) : "1.000"}
                  </span>
                </div>
              </div>

              {/* Chart */}
              <div className="chart-wrap">
                <RewardChart data={metrics} />
                <div className="chart-legend">
                  <span>
                    <span className="legend-dot cyan" />
                    Reward
                  </span>
                  <span>
                    <span className="legend-dot amber" />
                    Epsilon (dashed)
                  </span>
                  {metrics.length > 0 && (
                    <span style={{ marginLeft: "auto" }}>
                      {metrics.length} episodes recorded
                    </span>
                  )}
                </div>
              </div>
            </div>
          </section>
        </div>
      </main>
    </>
  );
}
