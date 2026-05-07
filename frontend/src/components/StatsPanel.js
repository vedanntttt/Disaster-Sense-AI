import React from "react";

function StatsPanel({ stats }) {
  if (!stats) {
    return (
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        {[1, 2, 3, 4].map((i) => (
          <div key={i} className="bg-slate-800 rounded-lg p-4 animate-pulse h-24" />
        ))}
      </div>
    );
  }

  const cards = [
    {
      label: "Total Processed",
      value: stats.total_processed,
      color: "text-blue-400",
      bg: "bg-blue-900/30",
    },
    {
      label: "Stored (High Priority)",
      value: stats.total_stored,
      color: "text-green-400",
      bg: "bg-green-900/30",
    },
    {
      label: "Discarded",
      value: stats.total_discarded,
      color: "text-yellow-400",
      bg: "bg-yellow-900/30",
    },
    {
      label: "Storage Reduction",
      value: `${stats.storage_reduction_pct}%`,
      color: "text-purple-400",
      bg: "bg-purple-900/30",
    },
  ];

  return (
    <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
      {cards.map((card, i) => (
        <div
          key={i}
          className={`${card.bg} border border-slate-700 rounded-lg p-4`}
        >
          <p className="text-slate-400 text-sm">{card.label}</p>
          <p className={`text-2xl font-bold ${card.color} mt-1`}>{card.value}</p>
        </div>
      ))}
    </div>
  );
}

export default StatsPanel;
