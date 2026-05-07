import React from "react";

const URGENCY_COLORS = {
  Critical: "bg-red-600",
  High: "bg-orange-500",
  Medium: "bg-yellow-500",
  Low: "bg-green-500",
};

const TYPE_COLORS = {
  Flood: "text-blue-400",
  Earthquake: "text-amber-400",
  Fire: "text-red-400",
  Cyclone: "text-purple-400",
  Landslide: "text-gray-400",
  "Non-disaster": "text-slate-500",
};

function LiveFeed({ feed, modelType = "llama", batchLoading = false, onReloadBert }) {
  const isBert = modelType === "bert";

  return (
    <div className="bg-slate-800 rounded-lg border border-slate-700 p-4 h-[500px] overflow-hidden flex flex-col">
      {/* Header */}
      <div className="flex items-center justify-between mb-3 flex-shrink-0">
        <h2 className="text-lg font-semibold text-white flex items-center gap-2">
          {isBert ? (
            <span className="w-2 h-2 bg-blue-500 rounded-full" />
          ) : (
            <span className="w-2 h-2 bg-green-500 rounded-full animate-pulse" />
          )}
          {isBert ? "BERT — Filtered Tweets" : "Live Disaster Feed"}
          {isBert && feed.length > 0 && (
            <span className="text-sm text-slate-400 font-normal ml-1">
              ({feed.length} tweets)
            </span>
          )}
        </h2>

        {isBert && onReloadBert && (
          <button
            onClick={onReloadBert}
            disabled={batchLoading}
            className="text-xs px-3 py-1 bg-blue-700 hover:bg-blue-600 disabled:bg-slate-600 text-white rounded transition"
          >
            {batchLoading ? "Loading..." : "Reload"}
          </button>
        )}
      </div>

      {/* Body */}
      <div className="space-y-2 overflow-y-auto flex-1 pr-2">
        {batchLoading ? (
          <div className="flex flex-col items-center justify-center h-full gap-3">
            <div className="w-8 h-8 border-2 border-blue-500 border-t-transparent rounded-full animate-spin" />
            <p className="text-slate-400 text-sm">Running BERT on dataset tweets...</p>
          </div>
        ) : feed.length === 0 ? (
          <p className="text-slate-500 text-center py-8">
            {isBert ? "Click Reload to run BERT predictions." : "Waiting for data..."}
          </p>
        ) : (
          feed.map((item, idx) => (
            <div
              key={idx}
              className="bg-slate-900/50 border border-slate-700 rounded p-3 hover:border-slate-600 transition"
            >
              <div className="flex items-center gap-2 mb-1">
                <span
                  className={`px-2 py-0.5 rounded text-xs font-medium text-white ${
                    URGENCY_COLORS[item.urgency] || "bg-slate-600"
                  }`}
                >
                  {item.urgency}
                </span>
                <span
                  className={`text-sm font-medium ${
                    TYPE_COLORS[item.disaster_type] || "text-slate-400"
                  }`}
                >
                  {item.disaster_type}
                </span>
                <span className="text-slate-500 text-xs ml-auto">
                  {item.confidence ? `${(item.confidence * 100).toFixed(1)}%` : ""}
                </span>
                {item.stored && (
                  <span className="text-green-400 text-xs">STORED</span>
                )}
              </div>
              <p className="text-slate-300 text-sm leading-relaxed">
                {item.text?.substring(0, 200)}
              </p>
              {item.location && (
                <p className="text-slate-500 text-xs mt-1">Location: {item.location}</p>
              )}
            </div>
          ))
        )}
      </div>
    </div>
  );
}

export default LiveFeed;
