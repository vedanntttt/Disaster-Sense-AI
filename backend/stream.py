"""
DisasterSense AI - Stream Processing Layer
Processes predictions in memory, triggers alerts, applies selective persistence.
"""

import json
import datetime
from typing import Optional
from collections import deque

from config import MIN_CONFIDENCE, URGENCY_THRESHOLD
from logger import research_logger


class StreamProcessor:
    """In-memory stream processor for disaster predictions."""

    # Urgency levels ordered from low to high
    URGENCY_ORDER = {"Low": 0, "Medium": 1, "High": 2, "Critical": 3}
    STORE_URGENCY = {"High", "Critical"}

    def __init__(self, db_store_fn=None, alert_fn=None, broadcast_fn=None):
        """
        Parameters
        ----------
        db_store_fn : callable
            Function to store a post in the database: fn(post_data) -> Post
        alert_fn : callable
            Function to trigger an alert: fn(alert_data)
        broadcast_fn : callable
            Function to broadcast updates to WebSocket clients: fn(data)
        """
        self.db_store_fn = db_store_fn
        self.alert_fn = alert_fn
        self.broadcast_fn = broadcast_fn

        # In-memory stats
        self.total_processed = 0
        self.total_stored = 0
        self.total_discarded = 0
        self.disaster_counts = {}

        # Recent feed (in-memory ring buffer)
        self.recent_feed = deque(maxlen=200)

        # Active alerts
        self.active_alerts = deque(maxlen=50)

    def process(self, text: str, prediction: dict) -> dict:
        """
        Process a single prediction through the stream.

        Steps:
        1. Update in-memory counters
        2. Check if alert should be triggered (urgency == Critical)
        3. Apply selective persistence filter
        4. Store if criteria met, discard otherwise
        5. Broadcast update to dashboard

        Returns
        -------
        dict with processing result
        """
        self.total_processed += 1

        result = {
            "text": text,
            "disaster_type": prediction["disaster_type"],
            "urgency": prediction["urgency"],
            "confidence": prediction["confidence"],
            "location": prediction.get("location", ""),
            "resources": json.dumps(prediction.get("resources", [])),
            "timestamp": datetime.datetime.utcnow().isoformat(),
            "stored": False,
            "alert_triggered": False,
        }

        # Track disaster type distribution
        dtype = prediction["disaster_type"]
        self.disaster_counts[dtype] = self.disaster_counts.get(dtype, 0) + 1

        # --- Alert check ---
        if prediction["urgency"] == "Critical":
            result["alert_triggered"] = True
            alert_data = {
                "text": text,
                "disaster_type": prediction["disaster_type"],
                "urgency": "Critical",
                "confidence": prediction["confidence"],
                "location": prediction.get("location", ""),
                "timestamp": result["timestamp"],
            }
            self.active_alerts.appendleft(alert_data)
            if self.alert_fn:
                self.alert_fn(alert_data)

        # --- Selective Persistence ---
        should_store = self._should_store(prediction)

        if should_store:
            self.total_stored += 1
            result["stored"] = True
            if self.db_store_fn:
                try:
                    self.db_store_fn(result)
                except Exception as e:
                    print(f"[Stream] DB store error: {e}")
        else:
            self.total_discarded += 1

        # Log research metrics
        research_logger.log_inference(
            inference_time=prediction.get("inference_time", 0),
            stored=should_store,
        )

        # Add to recent feed only if confidence passes minimum display threshold
        if prediction["confidence"] > 0.65:
            self.recent_feed.appendleft(result)

        # Broadcast to dashboard
        if self.broadcast_fn:
            self.broadcast_fn(result)

        return result

    def _should_store(self, prediction: dict) -> bool:
        """
        Selective persistence rules:
          - Critical urgency: always store (alert was triggered, confidence check only)
          - High urgency: store only if disaster_type != Non-disaster and confidence passes
          - Anything else: discard
        """
        urgency = prediction["urgency"]
        confidence = prediction["confidence"]

        if urgency == "Critical":
            return True  # alert already fired — always persist

        if urgency == "High":
            if prediction["disaster_type"] == "Non-disaster":
                return False
            return confidence > MIN_CONFIDENCE

        return False

    def get_stats(self) -> dict:
        """Get current aggregated statistics."""
        storage_reduction = 0.0
        if self.total_processed > 0:
            storage_reduction = round(
                (self.total_discarded / self.total_processed) * 100, 2
            )
        return {
            "total_processed": self.total_processed,
            "total_stored": self.total_stored,
            "total_discarded": self.total_discarded,
            "storage_reduction_pct": storage_reduction,
            "disaster_distribution": dict(self.disaster_counts),
            "recent_alerts_count": len(self.active_alerts),
        }

    def get_recent_feed(self, limit: int = 50) -> list:
        """Get recent feed items."""
        return list(self.recent_feed)[:limit]

    def get_alerts(self, limit: int = 20) -> list:
        """Get active alerts."""
        return list(self.active_alerts)[:limit]
