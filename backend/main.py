"""
DisasterSense AI - FastAPI Main Application
Entry point for the backend server.
"""

import json
import asyncio
from contextlib import asynccontextmanager
from typing import List

from fastapi import FastAPI, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.websockets import WebSocket, WebSocketDisconnect
from sqlalchemy.orm import Session

from config import BACKEND_HOST, BACKEND_PORT
from database import (
    init_db, get_db, store_disaster_post, store_alert,
    get_recent_posts, get_active_alerts, get_disaster_distribution,
    get_location_data, apply_retention_policy, get_aggregate_summary,
    SessionLocal,
)
from models import (
    PredictRequest, PredictResponse, DisasterPostSchema,
    AlertSchema, DashboardStats, HealthResponse,
)
from predictor import DisasterPredictor, BERTPredictor
from pipeline import DataPipeline
from stream import StreamProcessor
from alerts import AlertManager
from retention import RetentionManager
from logger import research_logger


# ============================================================
# Global Components
# ============================================================
predictor: DisasterPredictor = None
bert_predictor: BERTPredictor = None
active_model: str = "llama"  # "bert" | "llama"
pipeline: DataPipeline = None
stream_processor: StreamProcessor = None
alert_manager: AlertManager = None
retention_manager: RetentionManager = None

# WebSocket connections for live dashboard
ws_connections: list = []


def broadcast_to_ws(data: dict):
    """Queue data for broadcast to all connected WebSocket clients."""
    # This is a synchronous callback; actual sending happens asynchronously
    for ws_data in ws_connections:
        try:
            ws_data["queue"].put_nowait(data)
        except Exception:
            pass


def db_store_wrapper(post_data: dict):
    """Store post in database (called from stream processor)."""
    db = SessionLocal()
    try:
        store_disaster_post(db, post_data)
        if post_data.get("alert_triggered"):
            store_alert(db, post_data)
    finally:
        db.close()


def on_tweet(text: str):
    """Callback when a new tweet is received from the pipeline."""
    prediction = predictor.predict(text)
    stream_processor.process(text, prediction)


def retention_cleanup():
    """Run retention policy cleanup."""
    db = SessionLocal()
    try:
        apply_retention_policy(db)
    finally:
        db.close()


# ============================================================
# Lifespan
# ============================================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan: startup and shutdown."""
    global predictor, bert_predictor, pipeline, stream_processor, alert_manager, retention_manager

    print("=" * 60)
    print("  DisasterSense AI - Starting Up")
    print("=" * 60)

    # Init database
    try:
        init_db()
    except Exception as e:
        print(f"[Startup] DB init warning: {e}")
        print("[Startup] Backend will work without persistence.")

    # Init predictors
    predictor = DisasterPredictor()
    bert_predictor = BERTPredictor()

    # Init alert manager
    alert_manager = AlertManager()

    # Init stream processor
    stream_processor = StreamProcessor(
        db_store_fn=db_store_wrapper,
        alert_fn=alert_manager.trigger_alert,
        broadcast_fn=broadcast_to_ws,
    )

    # Init data pipeline — does NOT auto-start; use POST /admin/pipeline/start
    pipeline = DataPipeline(on_tweet_callback=on_tweet)

    # Init and start retention manager
    retention_manager = RetentionManager(cleanup_fn=retention_cleanup, interval_hours=6)
    retention_manager.start()

    print("[Startup] All components initialised.")
    print(f"[Startup] API running at http://{BACKEND_HOST}:{BACKEND_PORT}")
    print("=" * 60)

    yield  # App is running

    # Shutdown
    print("\n[Shutdown] Stopping components...")
    if pipeline:
        pipeline.stop()
    if retention_manager:
        retention_manager.stop()
    print("[Shutdown] Done.")


# ============================================================
# FastAPI App
# ============================================================
app = FastAPI(
    title="DisasterSense AI",
    description="Deep Learning-based Real-Time Disaster Intelligence System",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS (allow React frontend)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# API Endpoints
# ============================================================

@app.get("/health", response_model=HealthResponse)
def health_check():
    """Health check endpoint."""
    db_ok = False
    try:
        db = SessionLocal()
        db.execute("SELECT 1")
        db_ok = True
        db.close()
    except Exception:
        pass

    return HealthResponse(
        status="healthy",
        model_loaded=predictor.loaded if predictor else False,
        database_connected=db_ok,
    )


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    """
    Classify a text input for disaster type and urgency.

    Input: Raw text
    Output: disaster_type, urgency, confidence, location, resources
    """
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    result = predictor.predict(request.text)

    # Also process through stream
    stream_processor.process(request.text, result)

    return PredictResponse(
        disaster_type=result["disaster_type"],
        urgency=result["urgency"],
        confidence=result["confidence"],
        location=result.get("location"),
        resources=result.get("resources"),
    )


@app.get("/dashboard/stats", response_model=DashboardStats)
def get_dashboard_stats():
    """Get aggregated dashboard statistics."""
    stats = stream_processor.get_stats()
    return DashboardStats(**stats)


@app.get("/dashboard/feed")
def get_dashboard_feed(limit: int = 50):
    """Get live disaster feed (in-memory)."""
    return stream_processor.get_recent_feed(limit)


@app.get("/dashboard/alerts")
def get_dashboard_alerts(limit: int = 20):
    """Get active alerts."""
    return stream_processor.get_alerts(limit)


@app.get("/dashboard/posts", response_model=List[DisasterPostSchema])
def get_stored_posts(limit: int = 50, db: Session = Depends(get_db)):
    """Get stored high-priority posts from database."""
    return get_recent_posts(db, limit)


@app.get("/dashboard/distribution")
def get_distribution(db: Session = Depends(get_db)):
    """Get disaster type distribution from database."""
    return get_disaster_distribution(db)


@app.get("/dashboard/locations")
def get_locations(limit: int = 100, db: Session = Depends(get_db)):
    """Get location data for heatmap."""
    posts = get_location_data(db, limit)
    return [
        {
            "id": p.id,
            "location": p.location,
            "disaster_type": p.disaster_type,
            "urgency": p.urgency,
            "timestamp": p.timestamp.isoformat(),
        }
        for p in posts
    ]


@app.get("/research/metrics")
def get_research_metrics():
    """Get research logging metrics."""
    return research_logger.get_metrics()


@app.get("/model")
def get_model():
    """Get the currently active model."""
    return {"model": active_model, "bert_loaded": bert_predictor.loaded if bert_predictor else False}


@app.post("/model")
def set_model(body: dict):
    """Switch the active model ('bert' or 'llama')."""
    global active_model
    model = body.get("model", "llama")
    if model not in ("bert", "llama"):
        raise HTTPException(status_code=400, detail="model must be 'bert' or 'llama'")
    active_model = model
    return {"model": active_model}


@app.get("/batch-predict")
def batch_predict_endpoint(limit: int = 100):
    """Run BERT predictions on dataset tweets and return all results at once."""
    if bert_predictor is None:
        raise HTTPException(status_code=503, detail="BERT predictor not initialised yet.")
    if not bert_predictor.loaded:
        raise HTTPException(status_code=503, detail="BERT model failed to load. Check backend logs.")
    return _run_batch_bert(limit)


def _run_batch_bert(limit: int) -> list:
    """Synchronous batch BERT inference on dataset CSV."""
    from pathlib import Path
    import traceback

    csv_path = Path(__file__).resolve().parent.parent / "data" / "train.csv"
    if not csv_path.exists():
        print("[BatchPredict] train.csv not found.")
        return []

    try:
        import pandas as pd
        df = pd.read_csv(csv_path)
        texts = df["text"].dropna().tolist()[:limit]
    except Exception as e:
        print(f"[BatchPredict] CSV load error: {e}")
        return []

    try:
        predictions = bert_predictor.batch_predict(texts)
    except Exception as e:
        print(f"[BatchPredict] Inference error: {e}")
        traceback.print_exc()
        return []

    results = []
    for text, pred in zip(texts, predictions):
        results.append({
            "text": str(text),
            "disaster_type": str(pred.get("disaster_type", "Non-disaster")),
            "urgency": str(pred.get("urgency", "Low")),
            "confidence": float(pred.get("confidence", 0.0)),
            "location": str(pred.get("location", "")),
            "resources": list(pred.get("resources", [])),
            "stored": False,
        })
    return results


@app.post("/admin/retention/run")
def run_retention(db: Session = Depends(get_db)):
    """Manually trigger retention policy."""
    deleted = apply_retention_policy(db)
    return {"deleted_records": deleted}


@app.get("/admin/pipeline/status")
def get_pipeline_status():
    """Get current pipeline running state."""
    running = pipeline.running if pipeline else False
    return {"running": running}


@app.post("/admin/pipeline/start")
def start_pipeline():
    """Start the data pipeline."""
    if pipeline:
        pipeline.start()
        return {"status": "started", "running": True}
    raise HTTPException(status_code=500, detail="Pipeline not initialized.")


@app.post("/admin/pipeline/stop")
def stop_pipeline():
    """Stop the data pipeline."""
    if pipeline:
        pipeline.stop()
        return {"status": "stopped", "running": False}
    raise HTTPException(status_code=500, detail="Pipeline not initialized.")


# ============================================================
# WebSocket for real-time dashboard updates
# ============================================================
@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket endpoint for real-time dashboard updates."""
    await websocket.accept()

    import queue
    q = queue.Queue()
    ws_data = {"ws": websocket, "queue": q}
    ws_connections.append(ws_data)

    try:
        while True:
            # Check for data to send
            try:
                data = q.get_nowait()
                await websocket.send_json(data)
            except queue.Empty:
                await asyncio.sleep(0.5)

            # Check for incoming messages (keepalive)
            try:
                msg = await asyncio.wait_for(websocket.receive_text(), timeout=0.1)
            except asyncio.TimeoutError:
                pass

    except WebSocketDisconnect:
        ws_connections.remove(ws_data)
    except Exception:
        if ws_data in ws_connections:
            ws_connections.remove(ws_data)


# ============================================================
# Run
# ============================================================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host=BACKEND_HOST, port=BACKEND_PORT, reload=True)
