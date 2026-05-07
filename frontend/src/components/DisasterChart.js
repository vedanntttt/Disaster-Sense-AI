import React from "react";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Cell,
} from "recharts";

const COLORS = {
  Flood: "#3B82F6",
  Earthquake: "#F59E0B",
  Fire: "#EF4444",
  Cyclone: "#8B5CF6",
  Landslide: "#6B7280",
  "Non-disaster": "#475569",
};

function DisasterChart({ distribution }) {
  const data = Object.entries(distribution).map(([name, count]) => ({
    name,
    count,
  }));

  return (
    <div className="bg-slate-800 rounded-lg border border-slate-700 p-4">
      <h2 className="text-lg font-semibold text-white mb-3">
        Disaster Type Distribution
      </h2>

      {data.length === 0 ? (
        <p className="text-slate-500 text-center py-8">No data yet</p>
      ) : (
        <ResponsiveContainer width="100%" height={300}>
          <BarChart data={data}>
            <CartesianGrid strokeDasharray="3 3" stroke="#334155" />
            <XAxis
              dataKey="name"
              tick={{ fill: "#94A3B8", fontSize: 12 }}
              axisLine={{ stroke: "#475569" }}
            />
            <YAxis
              tick={{ fill: "#94A3B8", fontSize: 12 }}
              axisLine={{ stroke: "#475569" }}
            />
            <Tooltip
              contentStyle={{
                backgroundColor: "#1E293B",
                border: "1px solid #475569",
                borderRadius: "8px",
                color: "#E2E8F0",
              }}
            />
            <Bar dataKey="count" radius={[4, 4, 0, 0]}>
              {data.map((entry, index) => (
                <Cell
                  key={index}
                  fill={COLORS[entry.name] || "#64748B"}
                />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      )}
    </div>
  );
}

export default DisasterChart;
