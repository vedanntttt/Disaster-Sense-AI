"""
DisasterSense AI - Database Layer (PostgreSQL with SQLAlchemy)
"""

import datetime
from sqlalchemy import (
    create_engine, Column, Integer, String, Float, DateTime, Text, func
)
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker

from config import DATABASE_URL, RETENTION_DAYS

engine = create_engine(DATABASE_URL, echo=False)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


# ============================================================
# ORM Models
# ============================================================
class DisasterPost(Base):
    """Stores high-priority disaster posts after selective persistence filtering."""
    __tablename__ = "disaster_posts"

    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow, index=True)
    text = Column(Text, nullable=False)
    disaster_type = Column(String(50), nullable=False, index=True)
    urgency = Column(String(20), nullable=False, index=True)
    confidence = Column(Float, nullable=False)
    location = Column(String(255), nullable=True)
    resources = Column(Text, nullable=True)  # JSON string list


class AggregatedStats(Base):
    """Permanent aggregated statistics for the dashboard."""
    __tablename__ = "aggregated_stats"

    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)
    total_processed = Column(Integer, default=0)
    total_stored = Column(Integer, default=0)
    total_discarded = Column(Integer, default=0)
    disaster_type = Column(String(50), nullable=True)
    count = Column(Integer, default=0)


class AlertLog(Base):
    """Log of triggered alerts."""
    __tablename__ = "alert_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)
    text = Column(Text, nullable=False)
    disaster_type = Column(String(50), nullable=False)
    urgency = Column(String(20), nullable=False)
    confidence = Column(Float, nullable=False)
    location = Column(String(255), nullable=True)
    acknowledged = Column(Integer, default=0)


# ============================================================
# Database Operations
# ============================================================
def init_db():
    """Create all tables."""
    Base.metadata.create_all(bind=engine)
    print("[DB] Tables created / verified.")


def get_db():
    """FastAPI dependency: yields a DB session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def store_disaster_post(db, post_data: dict):
    """Insert a high-priority disaster post."""
    post = DisasterPost(
        text=post_data.get("text", ""),
        disaster_type=post_data["disaster_type"],
        urgency=post_data["urgency"],
        confidence=post_data["confidence"],
        location=post_data.get("location"),
        resources=post_data.get("resources"),
    )
    db.add(post)
    db.commit()
    db.refresh(post)
    return post


def store_alert(db, alert_data: dict):
    """Log a critical alert."""
    alert = AlertLog(
        text=alert_data.get("text", ""),
        disaster_type=alert_data["disaster_type"],
        urgency=alert_data["urgency"],
        confidence=alert_data["confidence"],
        location=alert_data.get("location"),
    )
    db.add(alert)
    db.commit()
    return alert


def get_recent_posts(db, limit=50):
    """Fetch recent disaster posts (newest first)."""
    return (
        db.query(DisasterPost)
        .order_by(DisasterPost.timestamp.desc())
        .limit(limit)
        .all()
    )


def get_active_alerts(db, limit=20):
    """Fetch recent unacknowledged alerts."""
    return (
        db.query(AlertLog)
        .filter(AlertLog.acknowledged == 0)
        .order_by(AlertLog.timestamp.desc())
        .limit(limit)
        .all()
    )


def get_disaster_distribution(db):
    """Get counts per disaster type."""
    results = (
        db.query(DisasterPost.disaster_type, func.count(DisasterPost.id))
        .group_by(DisasterPost.disaster_type)
        .all()
    )
    return {dtype: count for dtype, count in results}


def get_location_data(db, limit=100):
    """Get posts with location info for heatmap."""
    return (
        db.query(DisasterPost)
        .filter(DisasterPost.location.isnot(None))
        .filter(DisasterPost.location != "")
        .order_by(DisasterPost.timestamp.desc())
        .limit(limit)
        .all()
    )


def apply_retention_policy(db):
    """Delete records older than RETENTION_DAYS."""
    cutoff = datetime.datetime.utcnow() - datetime.timedelta(days=RETENTION_DAYS)
    deleted = (
        db.query(DisasterPost)
        .filter(DisasterPost.timestamp < cutoff)
        .delete()
    )
    db.commit()
    print(f"[Retention] Deleted {deleted} records older than {RETENTION_DAYS} days.")
    return deleted


def update_aggregated_stats(db, total_processed, total_stored, total_discarded,
                            disaster_type=None):
    """Update permanent aggregated statistics."""
    stat = AggregatedStats(
        total_processed=total_processed,
        total_stored=total_stored,
        total_discarded=total_discarded,
        disaster_type=disaster_type,
        count=1,
    )
    db.add(stat)
    db.commit()


def get_aggregate_summary(db):
    """Get overall aggregated summary."""
    result = db.query(
        func.sum(AggregatedStats.total_processed).label("processed"),
        func.sum(AggregatedStats.total_stored).label("stored"),
        func.sum(AggregatedStats.total_discarded).label("discarded"),
    ).first()
    return {
        "total_processed": result.processed or 0,
        "total_stored": result.stored or 0,
        "total_discarded": result.discarded or 0,
    }
