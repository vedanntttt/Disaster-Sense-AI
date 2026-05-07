"""
DisasterSense AI - Pydantic Schemas
"""

from datetime import datetime
from typing import Optional, List
from pydantic import BaseModel


class PredictRequest(BaseModel):
    text: str


class PredictResponse(BaseModel):
    disaster_type: str
    urgency: str
    confidence: float
    location: Optional[str] = None
    resources: Optional[List[str]] = None


class DisasterPostSchema(BaseModel):
    id: int
    timestamp: datetime
    text: str
    disaster_type: str
    urgency: str
    confidence: float
    location: Optional[str] = None
    resources: Optional[str] = None

    class Config:
        from_attributes = True


class AlertSchema(BaseModel):
    id: int
    timestamp: datetime
    text: str
    disaster_type: str
    urgency: str
    confidence: float
    location: Optional[str] = None
    acknowledged: int = 0

    class Config:
        from_attributes = True


class DashboardStats(BaseModel):
    total_processed: int
    total_stored: int
    total_discarded: int
    storage_reduction_pct: float
    disaster_distribution: dict
    recent_alerts_count: int


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    database_connected: bool
