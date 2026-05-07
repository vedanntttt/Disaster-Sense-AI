"""
DisasterSense AI - Dataset Download Helper
Provides instructions for downloading the Kaggle dataset.
"""

import os
import sys


def main():
    data_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    train_path = os.path.join(data_dir, "train.csv")
    test_path = os.path.join(data_dir, "test.csv")

    print("=" * 60)
    print("  DisasterSense AI - Dataset Setup")
    print("=" * 60)

    if os.path.exists(train_path):
        print(f"\n✓ train.csv found at: {train_path}")
    else:
        print(f"\n✗ train.csv NOT found at: {train_path}")

    if os.path.exists(test_path):
        print(f"✓ test.csv found at: {test_path}")
    else:
        print(f"✗ test.csv NOT found")

    if os.path.exists(train_path):
        print("\n✓ Dataset is already set up! You can proceed to training.")
        return

    print("\n" + "-" * 60)
    print("HOW TO GET THE DATASET:")
    print("-" * 60)
    print("""
Option 1: Download manually from Kaggle
  1. Go to: https://www.kaggle.com/competitions/nlp-getting-started/data
  2. Download train.csv and test.csv
  3. Place them in the data/ folder:
     data/
     ├── train.csv
     └── test.csv

Option 2: Use Kaggle CLI
  1. Install: pip install kaggle
  2. Set up your API key (~/.kaggle/kaggle.json)
  3. Run:
     kaggle competitions download -c nlp-getting-started
     unzip nlp-getting-started.zip -d data/

Option 3: Use Kaggle API in Python
  import kaggle
  kaggle.api.competition_download_files('nlp-getting-started', path='data/')
""")

    # Try Kaggle CLI
    try:
        import kaggle
        print("Kaggle library detected. Attempting download...")
        kaggle.api.competition_download_files("nlp-getting-started", path=data_dir)

        # Unzip if needed
        zip_path = os.path.join(data_dir, "nlp-getting-started.zip")
        if os.path.exists(zip_path):
            import zipfile
            with zipfile.ZipFile(zip_path, "r") as z:
                z.extractall(data_dir)
            os.remove(zip_path)
            print("✓ Dataset downloaded and extracted!")
        return
    except ImportError:
        print("Kaggle library not installed. Install with: pip install kaggle")
    except Exception as e:
        print(f"Auto-download failed: {e}")
        print("Please download manually using the instructions above.")


if __name__ == "__main__":
    main()
