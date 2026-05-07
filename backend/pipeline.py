"""
DisasterSense AI - Real-Time Data Pipeline
Streams tweets from the dataset CSV, Twitter API, or simulated data.
Priority: Twitter API > Dataset CSV > Simulated fallback.
"""

import time
import random
import threading
from pathlib import Path
from typing import Callable, Optional

from config import (
    TWITTER_BEARER_TOKEN,
    POLLING_INTERVAL,
    DISASTER_SEARCH_QUERIES,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "data" / "train.csv"

# Fallback simulated tweets (used only if dataset CSV is missing)
SIMULATED_TWEETS = [
    "Massive earthquake hits central Turkey, buildings collapsed, many trapped under rubble. Emergency rescue needed.",
    "Flooding in Jakarta has displaced thousands, water levels rising rapidly. Urgent evacuation underway.",
    "Wildfire spreading in California hills, evacuation orders issued for 3 counties. Firefighters need backup.",
    "Cyclone Mocha makes landfall in Myanmar, wind speeds over 175 km/h. Severe damage reported.",
    "Landslide in Peru buries village, at least 15 missing. Rescue teams deployed.",
    "Minor tremor felt in Los Angeles, no damage reported. All clear.",
    "Heavy rains in Mumbai cause waterlogging but situation is under control.",
    "Flash flood in Pakistan kills 20, hundreds stranded without food or water. SOS.",
    "I love sunny weather and going to the beach on weekends!",
    "New restaurant opened downtown, the food is amazing.",
]


class DataPipeline:
    """Manages real-time tweet streaming from dataset CSV, Twitter, or simulation."""

    def __init__(self, on_tweet_callback: Callable[[str], None]):
        self.callback = on_tweet_callback
        self.running = False
        self._thread: Optional[threading.Thread] = None

        self.use_twitter = bool(TWITTER_BEARER_TOKEN and
                                TWITTER_BEARER_TOKEN != "your_bearer_token_here")
        self.client = None

        # Dataset streaming state
        self._dataset_tweets: list = []
        self._dataset_index: int = 0
        self.use_dataset = False

        if self.use_twitter:
            self._init_twitter()
        else:
            self._init_dataset()

    def _init_twitter(self):
        try:
            import tweepy
            self.client = tweepy.Client(bearer_token=TWITTER_BEARER_TOKEN)
            print("[Pipeline] Twitter API client initialised.")
        except Exception as e:
            print(f"[Pipeline] Twitter init failed: {e}. Falling back to dataset.")
            self.use_twitter = False
            self._init_dataset()

    def _init_dataset(self):
        """Load tweets from the dataset CSV and shuffle them."""
        if not DATASET_PATH.exists():
            print(f"[Pipeline] Dataset not found at {DATASET_PATH}. Using simulated data.")
            return
        try:
            import pandas as pd
            df = pd.read_csv(DATASET_PATH)
            texts = df["text"].dropna().tolist()
            random.shuffle(texts)
            self._dataset_tweets = texts
            self._dataset_index = 0
            self.use_dataset = True
            print(f"[Pipeline] Loaded {len(texts)} tweets from dataset ({DATASET_PATH.name}).")
        except Exception as e:
            print(f"[Pipeline] Dataset load failed: {e}. Using simulated data.")

    def start(self):
        if self.running:
            return
        self.running = True
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()
        if self.use_twitter:
            source = "Twitter API"
        elif self.use_dataset:
            source = f"Dataset CSV ({len(self._dataset_tweets)} tweets)"
        else:
            source = "Simulated"
        print(f"[Pipeline] Started (interval={POLLING_INTERVAL}s, source={source})")

    def stop(self):
        self.running = False
        if self._thread:
            self._thread.join(timeout=5)
        print("[Pipeline] Stopped.")

    def _poll_loop(self):
        while self.running:
            try:
                tweets = self._fetch_tweets()
                for tweet_text in tweets:
                    if self.running:
                        self.callback(tweet_text)
            except Exception as e:
                print(f"[Pipeline] Error during polling: {e}")
            time.sleep(POLLING_INTERVAL)

    def _fetch_tweets(self) -> list:
        if self.use_twitter and self.client:
            return self._fetch_from_twitter()
        elif self.use_dataset:
            return self._fetch_from_dataset()
        else:
            return self._fetch_simulated()

    def _fetch_from_twitter(self) -> list:
        tweets = []
        query = random.choice(DISASTER_SEARCH_QUERIES) + " -is:retweet lang:en"
        try:
            response = self.client.search_recent_tweets(
                query=query, max_results=10,
                tweet_fields=["text", "created_at"]
            )
            if response.data:
                tweets = [tweet.text for tweet in response.data]
        except Exception as e:
            print(f"[Pipeline] Twitter fetch error: {e}")
        return tweets

    def _fetch_from_dataset(self) -> list:
        """Return the next 2-4 tweets from the dataset, cycling when exhausted."""
        count = random.randint(2, 4)
        batch = []
        for _ in range(count):
            if self._dataset_index >= len(self._dataset_tweets):
                # Reshuffle and restart for continuous streaming
                random.shuffle(self._dataset_tweets)
                self._dataset_index = 0
                print("[Pipeline] Dataset exhausted — reshuffling and restarting.")
            batch.append(self._dataset_tweets[self._dataset_index])
            self._dataset_index += 1
        return batch

    def _fetch_simulated(self) -> list:
        count = random.randint(1, 3)
        return random.sample(SIMULATED_TWEETS, min(count, len(SIMULATED_TWEETS)))
