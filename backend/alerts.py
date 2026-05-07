"""
DisasterSense AI - Alert System
Triggers and manages alerts for critical disaster events.
"""

import datetime
from collections import deque


class AlertManager:
    """Manages disaster alerts."""

    def __init__(self):
        self.alerts = deque(maxlen=100)
        self.alert_callbacks = []

    def register_callback(self, callback):
        """Register a function to be called when an alert fires."""
        self.alert_callbacks.append(callback)

    def trigger_alert(self, alert_data: dict):
        """
        Trigger a critical alert.

        Parameters
        ----------
        alert_data : dict
            Must contain: disaster_type, urgency, confidence, text
        """
        alert = {
            "id": len(self.alerts) + 1,
            "timestamp": datetime.datetime.utcnow().isoformat(),
            **alert_data,
        }

        self.alerts.appendleft(alert)

        print(f"\n{'='*60}")
        print(f"  *** CRITICAL ALERT ***")
        print(f"  Type     : {alert_data.get('disaster_type', 'Unknown')}")
        print(f"  Location : {alert_data.get('location', 'Unknown')}")
        print(f"  Confidence: {alert_data.get('confidence', 0):.2%}")
        print(f"  Text     : {alert_data.get('text', '')[:100]}")
        print(f"{'='*60}\n")

        # Notify registered callbacks
        for cb in self.alert_callbacks:
            try:
                cb(alert)
            except Exception as e:
                print(f"[Alert] Callback error: {e}")

    def get_recent_alerts(self, limit: int = 20) -> list:
        """Get recent alerts."""
        return list(self.alerts)[:limit]

    def acknowledge_alert(self, alert_id: int) -> bool:
        """Mark an alert as acknowledged."""
        for alert in self.alerts:
            if alert.get("id") == alert_id:
                alert["acknowledged"] = True
                return True
        return False
