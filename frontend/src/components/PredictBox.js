import React, { useState } from "react";

const URGENCY_COLORS = {
  Critical: "text-red-400 bg-red-900/30 border-red-700",
  High: "text-orange-400 bg-orange-900/30 border-orange-700",
  Medium: "text-yellow-400 bg-yellow-900/30 border-yellow-700",
  Low: "text-green-400 bg-green-900/30 border-green-700",
};

function PredictBox({ onPredict }) {
  const [text, setText] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!text.trim()) return;

    setLoading(true);
    setError(null);
    setResult(null);

    try {
      const res = await onPredict(text);
      setResult(res);
    } catch (err) {
      setError(err.message || "Prediction failed");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="bg-slate-800 rounded-lg border border-slate-700 p-4">
      <h2 className="text-lg font-semibold text-white mb-3">
        Manual Prediction
      </h2>

      <form onSubmit={handleSubmit} className="space-y-3">
        <textarea
          value={text}
          onChange={(e) => setText(e.target.value)}
          placeholder="Enter a tweet or text to classify..."
          className="w-full bg-slate-900 border border-slate-600 rounded-lg p-3 text-slate-200 resize-none h-24 focus:outline-none focus:border-blue-500"
        />
        <button
          type="submit"
          disabled={loading || !text.trim()}
          className="bg-blue-600 hover:bg-blue-700 disabled:bg-slate-600 text-white px-6 py-2 rounded-lg font-medium transition"
        >
          {loading ? "Classifying..." : "Classify"}
        </button>
      </form>

      {error && (
        <div className="mt-3 bg-red-900/30 border border-red-700 rounded p-3 text-red-300 text-sm">
          {error}
        </div>
      )}

      {result && (
        <div
          className={`mt-3 border rounded-lg p-4 ${
            URGENCY_COLORS[result.urgency] || "bg-slate-900 border-slate-700"
          }`}
        >
          <div className="grid grid-cols-2 gap-2 text-sm">
            <div>
              <span className="text-slate-400">Disaster Type:</span>
              <span className="ml-2 font-semibold">{result.disaster_type}</span>
            </div>
            <div>
              <span className="text-slate-400">Urgency:</span>
              <span className="ml-2 font-semibold">{result.urgency}</span>
            </div>
            <div>
              <span className="text-slate-400">Confidence:</span>
              <span className="ml-2 font-semibold">
                {(result.confidence * 100).toFixed(1)}%
              </span>
            </div>
            <div>
              <span className="text-slate-400">Location:</span>
              <span className="ml-2">{result.location || "N/A"}</span>
            </div>
            {result.resources && result.resources.length > 0 && (
              <div className="col-span-2">
                <span className="text-slate-400">Resources:</span>
                <span className="ml-2">
                  {result.resources.join(", ")}
                </span>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}

export default PredictBox;
