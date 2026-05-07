"""
DisasterSense AI - Run All Components
Convenience script to start the entire system.
"""

import os
import sys
import subprocess
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def check_prereqs():
    """Check that basic prerequisites are met."""
    print("Checking prerequisites...")

    # Check data
    train_csv = os.path.join(PROJECT_ROOT, "data", "train.csv")
    if not os.path.exists(train_csv):
        print("⚠  train.csv not found in data/")
        print("   Run: python scripts/download_data.py")
        print("   Or download from https://www.kaggle.com/competitions/nlp-getting-started/data")

    # Check saved models
    model_dir = os.path.join(PROJECT_ROOT, "models", "saved")
    has_lstm = os.path.exists(os.path.join(model_dir, "lstm_model.pt"))
    has_bert = os.path.exists(os.path.join(model_dir, "bert_model.pt"))

    if not has_lstm and not has_bert:
        print("⚠  No trained models found in models/saved/")
        print("   Train at least one model first:")
        print("   cd models && python train_lstm.py")
        print("   cd models && python train_bert.py")
        print("   (The backend will still work with keyword-based fallback)")
    else:
        if has_lstm:
            print("✓  LSTM model found")
        if has_bert:
            print("✓  BERT model found")

    # Check .env
    env_file = os.path.join(PROJECT_ROOT, ".env")
    if not os.path.exists(env_file):
        print("⚠  .env file not found. Copy .env.example to .env and configure it.")

    print()


def main():
    print("=" * 60)
    print("  DisasterSense AI - Starting All Components")
    print("=" * 60)
    print()

    check_prereqs()

    print("Starting backend server...")
    print("   Backend: http://localhost:8000")
    print("   Docs:    http://localhost:8000/docs")
    print()
    print("To start frontend separately:")
    print("   cd frontend && npm install && npm start")
    print()
    print("Press Ctrl+C to stop.")
    print()

    # Start the backend
    backend_dir = os.path.join(PROJECT_ROOT, "backend")
    os.chdir(backend_dir)

    try:
        subprocess.run(
            [sys.executable, "-m", "uvicorn", "main:app",
             "--host", "0.0.0.0", "--port", "8000", "--reload"],
        )
    except KeyboardInterrupt:
        print("\nShutting down...")


if __name__ == "__main__":
    main()
