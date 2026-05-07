"""
DisasterSense AI - Storage Retention Policy
Implements automatic cleanup of records older than RETENTION_DAYS.
"""

import threading
import time
import datetime

from config import RETENTION_DAYS


class RetentionManager:
    """Manages periodic cleanup of old records."""

    def __init__(self, cleanup_fn, interval_hours: int = 1):
        """
        Parameters
        ----------
        cleanup_fn : callable
            Function to call for cleanup (e.g., database.apply_retention_policy)
        interval_hours : int
            How often to run cleanup (in hours).
        """
        self.cleanup_fn = cleanup_fn
        self.interval = interval_hours * 3600  # Convert to seconds
        self.running = False
        self._thread = None

    def start(self):
        """Start the retention cleanup timer."""
        if self.running:
            return
        self.running = True
        self._thread = threading.Thread(target=self._cleanup_loop, daemon=True)
        self._thread.start()
        print(f"[Retention] Started (interval={self.interval // 3600}h, "
              f"retain={RETENTION_DAYS} days)")

    def stop(self):
        """Stop the retention cleanup timer."""
        self.running = False
        if self._thread:
            self._thread.join(timeout=5)

    def _cleanup_loop(self):
        """Periodically run cleanup."""
        while self.running:
            try:
                print(f"[Retention] Running cleanup at {datetime.datetime.utcnow()}")
                self.cleanup_fn()
            except Exception as e:
                print(f"[Retention] Cleanup error: {e}")
            time.sleep(self.interval)

    def run_once(self):
        """Run cleanup once (for manual trigger)."""
        try:
            self.cleanup_fn()
        except Exception as e:
            print(f"[Retention] Cleanup error: {e}")
