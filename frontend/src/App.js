import React, { useState, useEffect, useCallback, useRef } from "react";
import {
  getStats, getFeed, getAlerts, predict,
  getBatchFeed, setActiveModel,
  startPipeline, stopPipeline, getPipelineStatus,
} from "./api";
import StatsPanel from "./components/StatsPanel";
import LiveFeed from "./components/LiveFeed";
import AlertPanel from "./components/AlertPanel";
import DisasterChart from "./components/DisasterChart";
import PredictBox from "./components/PredictBox";

function App() {
  const [modelType, setModelType] = useState("llama");   // "bert" | "llama"
  const [llamaStats, setLlamaStats] = useState(null);
  const [llamaFeed, setLlamaFeed] = useState([]);
  const [llamaAlerts, setLlamaAlerts] = useState([]);

  const [bertStats, setBertStats] = useState(null);
  const [bertFeed, setBertFeed] = useState([]);
  const [bertAlerts, setBertAlerts] = useState([]);

  const stats = modelType === "llama" ? llamaStats : bertStats;
  const feed = modelType === "llama" ? llamaFeed : bertFeed;
  const alerts = modelType === "llama" ? llamaAlerts : bertAlerts;
  const [error, setError] = useState(null);
  const [batchLoading, setBatchLoading] = useState(false);
  const [pipelineRunning, setPipelineRunning] = useState(false);
  const [pipelineLoading, setPipelineLoading] = useState(false);
  const intervalRef = useRef(null);

  // ── LLaMA polling ──────────────────────────────────────────
  const fetchLlamaData = useCallback(async () => {
    try {
      const [statsRes, feedRes, alertsRes] = await Promise.all([
        getStats(),
        getFeed(30),
        getAlerts(10),
      ]);
      setLlamaStats(statsRes.data);
      setLlamaFeed(feedRes.data);
      setLlamaAlerts(alertsRes.data);
      setError(null);
    } catch {
      setError("Cannot connect to backend. Make sure it is running on port 8000.");
    }
  }, []);

  // ── BERT batch load ────────────────────────────────────────
  const fetchBertBatch = useCallback(async () => {
    setBatchLoading(true);
    setError(null);
    try {
      const res = await getBatchFeed(100);
      const results = res.data;
      setBertFeed(results);

      // Derive stats from batch results
      const stored = results.filter(
        (r) => r.urgency === "Critical" || r.urgency === "High"
      ).length;
      const discarded = results.length - stored;
      setBertStats({
        total_processed: results.length,
        total_stored: stored,
        total_discarded: discarded,
        storage_reduction_pct:
          results.length > 0
            ? Math.round((discarded / results.length) * 100 * 100) / 100
            : 0,
        disaster_distribution: results.reduce((acc, r) => {
          acc[r.disaster_type] = (acc[r.disaster_type] || 0) + 1;
          return acc;
        }, {}),
      });

      // Derive critical alerts from batch results
      setBertAlerts(
        results
          .filter((r) => r.urgency === "Critical")
          .map((r) => ({ ...r, timestamp: new Date().toISOString() }))
      );
    } catch {
      setError("Failed to load BERT batch predictions.");
    } finally {
      setBatchLoading(false);
    }
  }, []);

  // ── Pipeline controls ──────────────────────────────────────
  const handlePipelineStart = async () => {
    setPipelineLoading(true);
    try {
      await startPipeline();
      setPipelineRunning(true);
    } catch {
      setError("Failed to start pipeline.");
    } finally {
      setPipelineLoading(false);
    }
  };

  const handlePipelineStop = async () => {
    setPipelineLoading(true);
    try {
      await stopPipeline();
      setPipelineRunning(false);
    } catch {
      setError("Failed to stop pipeline.");
    } finally {
      setPipelineLoading(false);
    }
  };

  // ── Model switch ───────────────────────────────────────────
  const handleModelChange = useCallback(async (newModel) => {
    setModelType(newModel);
    try { await setActiveModel(newModel); } catch (_) {}

    // In 'bert' mode, batch inference is started manually via the Start button.
    // The useEffect will handle starting/stopping the LLaMA polling interval.
  }, []);

  // ── Initial setup: LLaMA polling + pipeline status ─────────
  useEffect(() => {
    if (modelType === "llama") {
      fetchLlamaData();
      intervalRef.current = setInterval(fetchLlamaData, 5000);
    }

    getPipelineStatus()
      .then((r) => setPipelineRunning(r.data.running))
      .catch(() => {});

    return () => {
      if (intervalRef.current) {
        clearInterval(intervalRef.current);
        intervalRef.current = null;
      }
    };
  }, [fetchLlamaData, modelType]);

  const handlePredict = async (text) => {
    try {
      const res = await predict(text);
      if (modelType === "llama") await fetchLlamaData();
      return res.data;
    } catch (err) {
      if (modelType === "llama") await fetchLlamaData().catch(() => {});
      throw new Error(
        err?.response?.data?.detail || err?.message || "Prediction failed."
      );
    }
  };

  // ── Render ─────────────────────────────────────────────────
  return (
    <div className="min-h-screen bg-slate-900 p-4">
      {/* Header */}
      <header className="mb-6 text-center">
        <h1 className="text-3xl font-bold text-white">DisasterSense AI</h1>
        <p className="text-slate-400 mt-1">Real-Time Disaster Intelligence Dashboard</p>

        {/* Model selector */}
        <div className="mt-4 inline-flex items-center gap-3 bg-slate-800 border border-slate-700 rounded-lg px-4 py-2">
          <span className="text-slate-400 text-sm font-medium">Model:</span>
          <button
            onClick={() => handleModelChange("bert")}
            className={`px-4 py-1.5 rounded-md text-sm font-semibold transition ${
              modelType === "bert"
                ? "bg-blue-600 text-white"
                : "text-slate-400 hover:text-white hover:bg-slate-700"
            }`}
          >
            BERT
          </button>
          <button
            onClick={() => handleModelChange("llama")}
            className={`px-4 py-1.5 rounded-md text-sm font-semibold transition ${
              modelType === "llama"
                ? "bg-purple-600 text-white"
                : "text-slate-400 hover:text-white hover:bg-slate-700"
            }`}
          >
            LLaMA (Live)
          </button>
        </div>

        {/* LLaMA pipeline controls */}
        {modelType === "llama" && (
          <div className="mt-3 inline-flex items-center gap-3 bg-slate-800/60 border border-slate-700 rounded-lg px-4 py-2">
            <span className="text-slate-400 text-sm">Pipeline:</span>
            <span
              className={`w-2 h-2 rounded-full ${
                pipelineRunning ? "bg-green-500 animate-pulse" : "bg-slate-500"
              }`}
            />
            <span className={`text-xs font-medium ${pipelineRunning ? "text-green-400" : "text-slate-500"}`}>
              {pipelineRunning ? "Running" : "Stopped"}
            </span>
            <button
              onClick={handlePipelineStart}
              disabled={pipelineRunning || pipelineLoading}
              className="px-3 py-1 rounded text-xs font-semibold bg-green-700 hover:bg-green-600 disabled:bg-slate-600 disabled:text-slate-400 text-white transition"
            >
              Start
            </button>
            <button
              onClick={handlePipelineStop}
              disabled={!pipelineRunning || pipelineLoading}
              className="px-3 py-1 rounded text-xs font-semibold bg-red-700 hover:bg-red-600 disabled:bg-slate-600 disabled:text-slate-400 text-white transition"
            >
              Stop
            </button>
          </div>
        )}

        {/* BERT batch controls */}
        {modelType === "bert" && (
          <div className="mt-3 inline-flex items-center gap-3 bg-slate-800/60 border border-slate-700 rounded-lg px-4 py-2">
            <span className="text-slate-400 text-sm">BERT Inference:</span>
            <button
              onClick={fetchBertBatch}
              disabled={batchLoading}
              className="px-3 py-1 rounded text-xs font-semibold bg-blue-600 hover:bg-blue-500 disabled:bg-slate-600 disabled:text-slate-400 text-white transition"
            >
              {batchLoading ? "Processing..." : "Start"}
            </button>
          </div>
        )}
      </header>

      {error && (
        <div className="bg-red-900/50 border border-red-500 text-red-200 px-4 py-3 rounded mb-4 text-center">
          {error}
        </div>
      )}

      {/* Stats */}
      <StatsPanel stats={stats} />

      {/* Main grid */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4 mt-4">
        <div className="lg:col-span-2">
          <LiveFeed
            feed={feed}
            modelType={modelType}
            batchLoading={batchLoading}
            onReloadBert={modelType === "bert" ? fetchBertBatch : undefined}
          />
        </div>
        <div>
          <AlertPanel alerts={alerts} />
        </div>
      </div>

      {/* Bottom row */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 mt-4">
        <DisasterChart distribution={stats?.disaster_distribution || {}} />
        <PredictBox onPredict={handlePredict} />
      </div>
    </div>
  );
}

export default App;
