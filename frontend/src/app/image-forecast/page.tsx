"use client";

import { useState } from "react";
import Image from "next/image";

// Signal color scheme
const CLASS_COLORS: Record<string, { bar: string; glow: string; text: string }> = {
  "M+": { bar: "#f59e0b", glow: "shadow-amber-400/60", text: "text-amber-400" },
  "X+": { bar: "#f43f5e", glow: "shadow-rose-500/60", text: "text-rose-400" },
  "C+": { bar: "#10b981", glow: "shadow-emerald-500/60", text: "text-emerald-400" },
  "SAFE": { bar: "#22d3ee", glow: "shadow-cyan-500/60", text: "text-cyan-400" },
};

export default function MultimodalForecastPage() {
  const [simulationId, setSimulationId] = useState("AR12673_20170906");
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<any>(null);
  const [error, setError] = useState("");

  const handlePredict = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoading(true);
    setError("");
    setResult(null);

    try {
      // The FastAPI gateway runs on 8000. 
      // The Phase 14 endpoint is at /api/v1/vision/forecast
      const payload = {
        image_paths: ["datasets/raw/sdo_images/synthetic/dummy.jpg"],
        telemetry: [[1e-5, 1e-4], [2e-5, 2e-4]],
        magnetic_features: [[0.5, 0.1, 0.2]],
        image_size: 256,
        use_uncertainty: true,
        mc_passes: 10
      };

      const response = await fetch("http://127.0.0.1:8000/api/v1/vision/forecast", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      
      const data = await response.json();
      if (!response.ok) {
        setError(data.detail || "Failed to fetch prediction.");
      } else {
        setResult(data);
      }
    } catch (err: any) {
      setError(err.message || "An unexpected error occurred. Make sure the backend is running.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div
      className="min-h-screen text-slate-100 flex flex-col items-center justify-start py-12 px-4 font-sans"
      style={{ background: "#030712" }}
    >
      {/* Background Grid */}
      <div className="fixed inset-0 mission-grid-bg pointer-events-none" />
      <div className="fixed inset-0 pointer-events-none" style={{ background: 'radial-gradient(ellipse at 50% 0%, rgba(34,211,238,0.06) 0%, transparent 60%)' }} />

      {/* Header */}
      <div className="relative w-full max-w-5xl mb-12 text-center animate-card-enter">
        <div className="inline-flex items-center gap-2 mb-4 px-4 py-1.5 rounded-full border border-cyan-400/30 bg-cyan-500/10 text-cyan-300 text-xs font-bold tracking-widest uppercase shadow-[0_0_15px_rgba(34,211,238,0.15)]">
          <span className="w-2 h-2 rounded-full bg-cyan-400 animate-pulse inline-block shadow-[0_0_8px_#22d3ee]" />
          AstroNova Multimodal Engine
        </div>
        <h1 className="text-5xl md:text-6xl font-black tracking-tighter mb-4 text-transparent bg-clip-text bg-gradient-to-r from-cyan-400 via-blue-400 to-purple-500">
          Spatiotemporal Flare Forecast
        </h1>
        <p className="text-slate-400 text-sm md:text-base max-w-2xl mx-auto leading-relaxed">
          Jointly analyzing GOES X-ray telemetry, SDO/AIA images, and magnetic features through our Vision-Language-Temporal Transformer architecture to predict flare events up to 24 hours out.
        </p>
      </div>

      <div className="relative w-full max-w-6xl grid grid-cols-1 lg:grid-cols-12 gap-8">
        {/* Left Column: Input Panel */}
        <div className="lg:col-span-4 space-y-6">
          <div className="glass-panel rounded-2xl p-6 animate-card-enter" style={{ animationDelay: '100ms' }}>
            <h2 className="text-xl font-bold mb-4 flex items-center gap-2 text-white">
              <svg className="w-5 h-5 text-cyan-400" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M13 10V3L4 14h7v7l9-11h-7z" />
              </svg>
              Observation Config
            </h2>
            <form onSubmit={handlePredict} className="flex flex-col gap-4">
              <div>
                <label className="text-xs font-bold text-slate-400 uppercase tracking-widest ml-1 mb-1 block">
                  Active Region ID
                </label>
                <input
                  type="text"
                  value={simulationId}
                  onChange={(e) => setSimulationId(e.target.value)}
                  className="w-full bg-slate-950/80 border border-slate-700/60 text-slate-200 rounded-xl px-4 py-3 text-sm focus:outline-none focus:ring-2 focus:ring-cyan-500/40 focus:border-cyan-400/50 transition-all"
                  placeholder="e.g. AR12673"
                  required
                />
              </div>
              
              <button
                type="submit"
                disabled={loading}
                className={`relative overflow-hidden w-full py-3.5 rounded-xl font-black text-sm uppercase tracking-wider transition-all transform active:scale-95 flex items-center justify-center gap-2 ${
                  loading
                    ? "bg-slate-800/60 text-slate-500 cursor-not-allowed border border-slate-700/40"
                    : "bg-gradient-to-r from-cyan-500 to-blue-600 text-slate-950 shadow-[0_0_25px_rgba(34,211,238,0.35)] border border-cyan-400/30 hover:shadow-[0_0_35px_rgba(34,211,238,0.5)]"
                }`}
              >
                {!loading && <span className="animate-shimmer absolute inset-0" />}
                {loading ? (
                  <>
                    <span className="w-4 h-4 rounded-full border-2 border-slate-500 border-t-cyan-400 animate-spin" />
                    Running Inference...
                  </>
                ) : (
                  <>▶ Run Forecast</>
                )}
              </button>
            </form>

            {error && (
              <div className="mt-4 bg-rose-500/10 border border-rose-400/30 text-rose-400 px-4 py-3 rounded-xl text-sm">
                <span className="font-bold">Error:</span> {error}
              </div>
            )}
          </div>
          
          <div className="glass-card rounded-2xl p-6 animate-card-enter" style={{ animationDelay: '200ms' }}>
             <h3 className="text-sm font-bold text-white mb-3 uppercase tracking-wider">System Status</h3>
             <ul className="space-y-2.5 text-xs font-mono">
               <li className="flex justify-between"><span className="text-slate-400">Vision Encoder</span><span className="text-emerald-400 font-bold">ONLINE</span></li>
               <li className="flex justify-between"><span className="text-slate-400">Temporal Transformer</span><span className="text-emerald-400 font-bold">ONLINE</span></li>
               <li className="flex justify-between"><span className="text-slate-400">GOES Telemetry Sync</span><span className="text-cyan-400 font-bold">SYNCED</span></li>
               <li className="flex justify-between"><span className="text-slate-400">SDO/AIA Stream</span><span className="flex items-center gap-1.5"><span className="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-pulse" /><span className="text-emerald-400 font-bold">LIVE</span></span></li>
             </ul>
          </div>
        </div>

        {/* Right Column: Output Panel */}
        <div className="lg:col-span-8 space-y-6">
          {!result && !loading && (
             <div className="h-full min-h-[400px] flex items-center justify-center rounded-2xl border border-dashed border-slate-700/40 bg-slate-900/20">
               <p className="text-slate-600 font-medium">Initialize forecast to view multimodal analysis.</p>
             </div>
          )}
          
          {loading && (
             <div className="h-full min-h-[400px] flex flex-col items-center justify-center gap-4 rounded-2xl border border-cyan-400/20 glass-panel">
               <div className="relative w-16 h-16">
                 <div className="absolute inset-0 rounded-full border-t-2 border-cyan-400 animate-spin"></div>
                 <div className="absolute inset-2 rounded-full border-l-2 border-blue-400 animate-spin" style={{ animationDirection: 'reverse' }}></div>
               </div>
               <p className="text-cyan-400 animate-pulse text-sm font-bold tracking-widest uppercase">Processing Multimodal Tensors</p>
             </div>
          )}

          {result && (
            <div className="space-y-6 animate-card-enter">
              {/* Visualizations Row */}
              <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                
                {/* Predicted Image Panel */}
                <div className="rounded-2xl overflow-hidden border border-slate-800/60 glass-panel group animate-card-enter" style={{ animationDelay: '100ms' }}>
                  <div className="bg-slate-950/80 px-4 py-2.5 border-b border-slate-800/60 flex justify-between items-center">
                    <span className="text-xs font-bold text-white uppercase tracking-widest">AI Forecast (t+60m)</span>
                    <span className="text-[10px] font-mono bg-cyan-500/15 text-cyan-300 px-2 py-0.5 rounded-full border border-cyan-400/30">Synthetic Vision</span>
                  </div>
                  <div className="aspect-square bg-slate-950 relative flex items-center justify-center overflow-hidden">
                    {result.predicted_image_base64 ? (
                      <img 
                        src={`data:image/jpeg;base64,${result.predicted_image_base64}`} 
                        alt="Predicted Solar Image" 
                        className="w-full h-full object-cover opacity-90 group-hover:scale-105 transition-transform duration-700 mix-blend-screen"
                      />
                    ) : (
                       <div className="text-slate-600 font-mono text-sm">Image Decoder Disabled</div>
                    )}
                    {/* Disclaimer Overlay */}
                    <div className="absolute bottom-2 left-2 right-2 bg-slate-950/70 backdrop-blur-sm px-2 py-1 rounded-lg text-[9px] text-slate-400 text-center border border-slate-800/60">
                      {result.scientific_disclaimer.split(".")[0]}
                    </div>
                  </div>
                </div>

                {/* Heatmap Panel */}
                <div className="rounded-2xl overflow-hidden border border-slate-800/60 glass-panel group animate-card-enter" style={{ animationDelay: '200ms' }}>
                  <div className="bg-slate-950/80 px-4 py-2.5 border-b border-slate-800/60 flex justify-between items-center">
                    <span className="text-xs font-bold text-white uppercase tracking-widest">Spatial Attention</span>
                    <span className="text-[10px] font-mono bg-purple-500/15 text-purple-300 px-2 py-0.5 rounded-full border border-purple-400/30">Grad-CAM</span>
                  </div>
                  <div className="aspect-square bg-slate-950 relative flex items-center justify-center overflow-hidden">
                    {result.flare_heatmap_base64 ? (
                      <img 
                        src={`data:image/jpeg;base64,${result.flare_heatmap_base64}`} 
                        alt="Attention Heatmap" 
                        className="w-full h-full object-cover opacity-90 group-hover:scale-105 transition-transform duration-700 mix-blend-screen"
                      />
                    ) : (
                      <div className="text-slate-600 font-mono text-sm">Heatmap Unavailable</div>
                    )}
                  </div>
                </div>

              </div>

              {/* Horizons Panel */}
              <div className="glass-panel rounded-2xl p-6 relative overflow-hidden animate-card-enter" style={{ animationDelay: '300ms' }}>
                <div className="scan-beam" />
                <h3 className="text-sm font-bold text-white mb-4 uppercase tracking-wider border-b border-slate-800/60 pb-2">
                  Multi-Horizon Risk Assessment
                </h3>
                
                <div className="space-y-4">
                  {result.horizons.map((hz: any) => {
                    const prob = hz.probability_M_plus * 100;
                    const c = hz.predicted_class.includes("M") || hz.predicted_class.includes("X") 
                      ? CLASS_COLORS["M+"] 
                      : (hz.predicted_class.includes("C") ? CLASS_COLORS["C+"] : CLASS_COLORS["SAFE"]);
                      
                    return (
                      <div key={hz.horizon} className="glass-card rounded-xl p-4 flex flex-col md:flex-row md:items-center gap-4 hover:border-cyan-500/30 transition-colors">
                        
                        <div className="w-24 shrink-0">
                          <span className="text-xs font-bold text-slate-300 uppercase tracking-widest bg-slate-900/80 px-2.5 py-1 rounded-lg border border-slate-700/40">
                            {hz.horizon_display}
                          </span>
                        </div>
                        
                        <div className="flex-1 space-y-1.5">
                          <div className="flex justify-between text-xs">
                            <span className="text-slate-400">M-Class+ Probability</span>
                            <span className={`font-mono font-bold ${c.text}`}>{prob.toFixed(1)}%</span>
                          </div>
                          <div className="h-2 bg-slate-800/80 rounded-full overflow-hidden border border-slate-700/40">
                            <div 
                              className="h-full rounded-full transition-all duration-1000 ease-out"
                              style={{ 
                                width: `${Math.max(prob, 1)}%`,
                                backgroundColor: c.bar,
                                boxShadow: `0 0 12px ${c.bar}60`
                              }}
                            />
                          </div>
                          {hz.uncertainty_M_plus !== null && (
                            <div className="text-[10px] text-slate-500 font-mono text-right">
                              ± {(hz.uncertainty_M_plus * 100).toFixed(1)}% epistemic
                            </div>
                          )}
                        </div>
                        
                        <div className="w-24 shrink-0 text-right">
                          <span 
                            className="text-[10px] font-black uppercase tracking-wider px-2.5 py-1 rounded-full border"
                            style={{ 
                              color: c.bar, 
                              borderColor: `${c.bar}40`,
                              backgroundColor: `${c.bar}15` 
                            }}
                          >
                            {hz.predicted_class}
                          </span>
                        </div>
                        
                      </div>
                    );
                  })}
                </div>
              </div>

            </div>
          )}
        </div>
      </div>
    </div>
  );
}
