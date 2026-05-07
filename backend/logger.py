"""
DisasterSense AI - Research Logging Module
Logs inference times, discarded posts, and storage reduction metrics.
"""

import os
import json
import datetime
from collections import deque
from loguru import logger

# Setup log directory
LOG_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "logs")
os.makedirs(LOG_DIR, exist_ok=True)

# Configure loguru
logger.add(
    os.path.join(LOG_DIR, "inference_{time:YYYY-MM-DD}.log"),
    rotation="1 day",
    retention="30 days",
    format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}",
    level="INFO",
)


class ResearchLogger:
    """Tracks and logs research metrics."""

    def __init__(self):
        self.inference_times = deque(maxlen=10000)
        self.total_inferences = 0
        self.total_stored = 0
        self.total_discarded = 0

    def log_inference(self, inference_time: float, stored: bool):
        """Log a single inference event."""
        self.total_inferences += 1
        self.inference_times.append(inference_time)

        if stored:
            self.total_stored += 1
        else:
            self.total_discarded += 1

        logger.info(
            f"inference_time={inference_time:.4f}s | "
            f"stored={stored} | "
            f"total={self.total_inferences} | "
            f"discarded={self.total_discarded}"
        )

    def get_metrics(self) -> dict:
        """Get aggregated research metrics."""
        times = list(self.inference_times)
        avg_time = sum(times) / len(times) if times else 0
        max_time = max(times) if times else 0
        min_time = min(times) if times else 0

        storage_reduction = 0.0
        if self.total_inferences > 0:
            storage_reduction = (self.total_discarded / self.total_inferences) * 100

        metrics = {
            "total_inferences": self.total_inferences,
            "avg_inference_time_s": round(avg_time, 4),
            "max_inference_time_s": round(max_time, 4),
            "min_inference_time_s": round(min_time, 4),
            "total_stored": self.total_stored,
            "total_discarded": self.total_discarded,
            "storage_reduction_pct": round(storage_reduction, 2),
        }

        logger.info(f"Research metrics: {json.dumps(metrics)}")
        return metrics


# Singleton instance
research_logger = ResearchLogger()
