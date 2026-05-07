# DisasterSense AI

**Deep Learning-based Real-Time Disaster Intelligence System using NLP**

## Overview
DisasterSense AI detects disaster-related social media posts in real time, classifies disaster type and urgency level, extracts key entities (location, resources), triggers alerts, and stores only high-priority posts using selective persistence.

## Folder Structure
```
DL+NLP/
├── backend/           # FastAPI backend server
│   ├── main.py        # FastAPI app entry point
│   ├── config.py      # Configuration settings
│   ├── database.py    # PostgreSQL database layer
│   ├── models.py      # Pydantic schemas
│   ├── predictor.py   # Model inference engine
│   ├── pipeline.py    # Real-time data pipeline
│   ├── stream.py      # Stream processing layer
│   ├── alerts.py      # Alert system
│   ├── retention.py   # Storage retention policy
│   └── logger.py      # Research logging
├── models/            # ML model training & saved models
│   ├── train_lstm.py  # LSTM model training
│   ├── train_bert.py  # BERT model training
│   ├── preprocess.py  # Data preprocessing
│   ├── evaluate.py    # Model evaluation
│   └── saved/         # Saved models & tokenizers
├── frontend/          # React + Tailwind dashboard
│   ├── public/
│   ├── src/
│   └── package.json
├── data/              # Dataset folder (place CSV files here)
│   └── .gitkeep
├── scripts/           # Utility scripts
│   ├── setup_db.py    # Database setup
│   ├── download_data.py
│   └── run_all.py     # Run entire pipeline
├── requirements.txt   # Python dependencies
├── .env.example       # Environment variables template
└── README.md
```

## Dataset Setup
1. Download the **Kaggle Disaster Tweets** dataset from:
   https://www.kaggle.com/competitions/nlp-getting-started/data
2. Place the CSV files (`train.csv`, `test.csv`) directly inside the `data/` folder:
   ```
   data/
   ├── train.csv
   └── test.csv
   ```

## Quick Start

### 1. Install Python Dependencies
```bash
pip install -r requirements.txt
```

### 2. Setup PostgreSQL Database
```bash
python scripts/setup_db.py
```

### 3. Train Models
```bash
# Train LSTM model
python models/train_lstm.py

# Train BERT model
python models/train_bert.py
```

### 4. Start Backend
```bash
cd backend
uvicorn main:app --reload --port 8000
```

### 5. Start Frontend
```bash
cd frontend
npm install
npm start
```

### 6. Run Real-Time Pipeline
```bash
python scripts/run_all.py
```

## API Endpoints
- `POST /predict` — Classify a text input
- `GET /dashboard/stats` — Get aggregated statistics
- `GET /dashboard/feed` — Get live disaster feed
- `GET /dashboard/alerts` — Get active alerts
- `GET /health` — Health check

## Environment Variables
Copy `.env.example` to `.env` and fill in your values.
