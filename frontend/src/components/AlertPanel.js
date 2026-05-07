import React from "react";

function AlertPanel({ alerts }) {
  return (
    <div className="bg-slate-800 rounded-lg border border-slate-700 p-4 h-[500px] overflow-hidden">
      <h2 className="text-lg font-semibold text-red-400 mb-3 flex items-center gap-2">
        <span className="w-2 h-2 bg-red-500 rounded-full animate-pulse" />
        Critical Alerts
        {alerts.length > 0 && (
          <span className="bg-red-600 text-white text-xs rounded-full px-2 py-0.5 ml-auto">
            {alerts.length}
          </span>
        )}
      </h2>

      <div className="space-y-2 overflow-y-auto h-[calc(100%-40px)] pr-2">
        {alerts.length === 0 ? (
          <p className="text-slate-500 text-center py-8">
            No active alerts
          </p>
        ) : (
          alerts.map((alert, idx) => (
            <div
              key={idx}
              className="bg-red-900/20 border border-red-800 rounded p-3"
            >
              <div className="flex items-center gap-2 mb-1">
                <span className="bg-red-600 text-white px-2 py-0.5 rounded text-xs font-bold">
                  CRITICAL
                </span>
                <span className="text-red-300 text-sm font-medium">
                  {alert.disaster_type}
                </span>
                <span className="text-slate-500 text-xs ml-auto">
                  {alert.timestamp
                    ? new Date(alert.timestamp).toLocaleTimeString()
                    : ""}
                </span>
              </div>
              <p className="text-red-200 text-sm">
                {alert.text?.substring(0, 150)}
              </p>
              {alert.location && (
                <p className="text-red-400 text-xs mt-1">
                  Location: {alert.location}
                </p>
              )}
            </div>
          ))
        )}
      </div>
    </div>
  );
}

export default AlertPanel;
