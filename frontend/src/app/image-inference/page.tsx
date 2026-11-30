"use client";

import { useState } from "react";

// Signal color scheme aligned with ASTRONOVA design system
const CLASS_SIGNAL = [
  { label: "Class 0 — Safe",     bar: "#22d3ee", glow: "shadow-cyan-500/60",    badge: "bg-cyan-500/15 text-cyan-300 border-cyan-400/40",      dot: "bg-cyan-400",    ring: "ring-cyan-500"    },
  { label: "Class 1 — Normal",   bar: "#10b981", glow: "shadow-emerald-500/60",  badge: "bg-emerald-500/15 text-emerald-300 border-emerald-400/40", dot: "bg-emerald-400", ring: "ring-emerald-500" },
  { label: "Class 2 — Caution",  bar: "#f59e0b", glow: "shadow-amber-400/60",   badge: "bg-amber-500/15 text-amber-300 border-amber-400/40",    dot: "bg-amber-400",   ring: "ring-amber-400"   },
  { label: "Class 3 — Warning",  bar: "#f97316", glow: "shadow-orange-500/60",  badge: "bg-orange-500/15 text-orange-300 border-orange-400/40",  dot: "bg-orange-400",  ring: "ring-orange-500"  },
  { label: "Class 4 — Critical", bar: "#f43f5e", glow: "shadow-rose-500/60",    badge: "bg-rose-500/15 text-rose-300 border-rose-400/40",        dot: "bg-rose-400",    ring: "ring-rose-500"    },
];

export default function ImageInferencePage() {
  const [flareId, setFlareId] = useState("flare_00001");
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<any>(null);
  const [error, setError] = useState("");

  const handlePredict = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoading(true);
    setError("");
    setResult(null);

    try {
      const response = await fetch(
        `http://127.0.0.1:8004/api/v1/forecast/image-inference?flare_id=${flareId}`
      );
      const data = await response.json();
      if (!response.ok || data.error) {
        setError(data.error || "Failed to fetch prediction.");
      } else {
        setResult(data);
      }
    } catch (err: any) {
      setError(err.message || "An unexpected error occurred.");
    } finally {
      setLoading(false);
    }
  };

  const predictedSignal = result ? CLASS_SIGNAL[result.predicted_class] : null;

  return (
    <div
      className="min-h-screen text-slate-100 flex flex-col items-center justify-start py-12 px-4"
      style={{ background: "#030712" }}
    >
      {/* Background Grid */}
      <div className="fixed inset-0 mission-grid-bg pointer-events-none" />
      <div className="fixed inset-0 pointer-events-none" style={{ background: 'radial-gradient(ellipse at 50% 0%, rgba(34,211,238,0.06) 0%, transparent 60%)' }} />

      {/* Header */}
      <div className="relative w-full max-w-2xl mb-8 text-center animate-card-enter">
        <div className="inline-flex items-center gap-2 mb-3 px-4 py-1 rounded-full border border-cyan-400/30 bg-cyan-500/10 text-cyan-300 text-xs font-bold tracking-widest uppercase shadow-[0_0_15px_rgba(34,211,238,0.15)]">
          <span className="w-2 h-2 rounded-full bg-cyan-400 animate-pulse inline-block shadow-[0_0_8px_#22d3ee]" />
          AstroNova — Live Signal Monitor
        </div>
        <h1 className="text-5xl font-black tracking-tighter mb-3 text-transparent bg-clip-text bg-gradient-to-r from-cyan-400 via-blue-400 to-purple-500">
          Solar Flare Classifier
        </h1>
        <p className="text-slate-400 text-sm max-w-lg mx-auto leading-relaxed">
          Submit a Flare ID to run live inference through the trained MLP model.
          Results are color-coded by hazard signal level.
        </p>
      </div>

      {/* Signal Legend */}
      <div className="relative w-full max-w-2xl flex flex-wrap justify-center gap-2 mb-8">
        {CLASS_SIGNAL.map((sig, i) => (
          <span
            key={i}
            className={`flex items-center gap-1.5 px-3 py-1 rounded-full border text-xs font-semibold ${sig.badge}`}
          >
            <span className={`w-2 h-2 rounded-full ${sig.dot}`} />
            {sig.label}
          </span>
        ))}
      </div>

      {/* Main Card */}
      <div className="relative w-full max-w-2xl glass-panel rounded-2xl p-8 animate-card-enter" style={{ animationDelay: '100ms' }}>
        <div className="scan-beam" />
        {/* Input Form */}
        <form onSubmit={handlePredict} className="flex flex-col gap-3 mb-8">
          <label className="text-xs font-bold text-slate-400 uppercase tracking-widest ml-1">
            Flare ID Sequence
          </label>
          <div className="flex gap-3">
            <input
              type="text"
              value={flareId}
              onChange={(e) => setFlareId(e.target.value)}
              className="flex-1 bg-slate-950/80 border border-slate-700/60 text-slate-200 rounded-xl px-4 py-3 text-sm font-mono focus:outline-none focus:ring-2 focus:ring-cyan-500/40 focus:border-cyan-400/50 placeholder-slate-600 transition-all"
              placeholder="e.g. flare_00001"
              required
            />
            <button
              id="predict-btn"
              type="submit"
              disabled={loading}
              className={`relative overflow-hidden px-8 py-3 rounded-xl font-black text-sm uppercase tracking-wider transition-all transform active:scale-95 ${
                loading
                  ? "bg-slate-800/60 text-slate-500 cursor-not-allowed border border-slate-700/40"
                  : "bg-gradient-to-r from-cyan-500 to-blue-600 text-slate-950 shadow-[0_0_25px_rgba(34,211,238,0.35)] border border-cyan-400/30 hover:shadow-[0_0_35px_rgba(34,211,238,0.5)]"
              }`}
            >
              {!loading && <span className="animate-shimmer absolute inset-0" />}
              {loading ? (
                <span className="flex items-center gap-2">
                  <span className="w-3 h-3 rounded-full border-2 border-slate-500 border-t-cyan-400 animate-spin inline-block" />
                  Scanning...
                </span>
              ) : "▶ Predict"}
            </button>
          </div>
        </form>

        {/* Error Banner */}
        {error && (
          <div className="bg-rose-500/10 border border-rose-400/30 text-rose-400 px-4 py-3 rounded-xl mb-6 text-sm flex items-start gap-2">
            <span className="text-rose-500 font-black mt-0.5">✕</span>
            <div><span className="font-bold text-rose-400">Error:</span> {error}</div>
          </div>
        )}

        {/* Results */}
        {result && predictedSignal && (
          <div className="rounded-xl overflow-hidden border border-slate-800/60 animate-card-enter" style={{ animationDelay: '150ms' }}>
            {/* Signal Header Bar */}
            <div
              className="flex items-center justify-between px-6 py-4"
              style={{
                background: `linear-gradient(135deg, rgba(15,23,42,0.95), rgba(15,23,42,0.8))`,
                borderBottom: `2px solid ${predictedSignal.bar}40`,
              }}
            >
              <div className="flex items-center gap-3">
                <span
                  className={`w-4 h-4 rounded-full animate-pulse ring-2 ring-offset-1 ring-offset-slate-950 ${predictedSignal.dot} ${predictedSignal.ring}`}
                />
                <h2 className="text-lg font-black text-white tracking-wide">Inference Results</h2>
              </div>
              <span
                className={`text-xs font-black px-3 py-1.5 rounded-full border tracking-wider uppercase ${predictedSignal.badge}`}
              >
                {predictedSignal.label}
              </span>
            </div>

            {/* Meta Info */}
            <div className="grid grid-cols-2 gap-px bg-slate-800/40">
              <div className="bg-slate-950/80 px-5 py-4">
                <p className="text-xs text-slate-500 uppercase tracking-widest mb-1">Flare ID</p>
                <p className="font-mono text-sm text-cyan-300">{result.flare_id}</p>
              </div>
              <div className="bg-slate-950/80 px-5 py-4">
                <p className="text-xs text-slate-500 uppercase tracking-widest mb-1">Timestamp</p>
                <p className="font-mono text-sm text-amber-300">{result.timestamp}</p>
              </div>
            </div>

            {/* Probability Bars */}
            <div className="bg-slate-950/60 px-6 py-6 space-y-4">
              <p className="text-xs text-slate-400 uppercase tracking-widest mb-4 font-bold">
                Signal Probability Distribution
              </p>
              {result.probabilities.map((prob: number, index: number) => {
                const sig = CLASS_SIGNAL[index];
                const isActive = index === result.predicted_class;
                return (
                  <div key={index} className="flex items-center gap-4">
                    <div className={`w-3 h-3 rounded-full flex-shrink-0 ${sig.dot} ${isActive ? "ring-2 ring-offset-1 ring-offset-slate-950 " + sig.ring : "opacity-40"}`} />
                    <div className="w-28 text-xs font-mono text-slate-500 truncate">
                      {isActive ? (
                        <span className="text-white font-bold">{sig.label.split("—")[0].trim()}</span>
                      ) : sig.label.split("—")[0].trim()}
                    </div>
                    <div className="flex-1 h-2.5 bg-slate-800/80 rounded-full overflow-hidden border border-slate-700/40">
                      <div
                        className="h-full rounded-full transition-all duration-1000 ease-out"
                        style={{
                          width: `${Math.max(prob * 100, 0.5)}%`,
                          background: isActive ? sig.bar : "#334155",
                          boxShadow: isActive ? `0 0 10px ${sig.bar}70` : "none",
                          opacity: isActive ? 1 : 0.5,
                        }}
                      />
                    </div>
                    <div className={`w-12 text-right text-xs font-mono ${isActive ? "text-white font-bold" : "text-slate-600"}`}>
                      {(prob * 100).toFixed(1)}%
                    </div>
                  </div>
                );
              })}
            </div>

            {/* Footer Status Line */}
            <div
              className="px-6 py-3 text-xs font-mono flex items-center justify-between"
              style={{ background: `${predictedSignal.bar}10`, borderTop: `1px solid ${predictedSignal.bar}25` }}
            >
              <span className="text-slate-500">AstroNova MLP v1.0 · 2560-dim spectral embedding</span>
              <span style={{ color: predictedSignal.bar }}>● SIGNAL CLASSIFIED</span>
            </div>
          </div>
        )}
      </div>

      {/* Bottom hint */}
      <p className="relative mt-6 text-slate-600 text-xs text-center">
        Try: <span className="text-slate-400 font-mono">flare_00001</span> · <span className="text-slate-400 font-mono">flare_00002</span> · <span className="text-slate-400 font-mono">flare_00010</span>
      </p>
    </div>
  );
}
