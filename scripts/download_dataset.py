"""Download the versioned Kaggle chest X-ray dataset."""
import argparse
import kagglehub
from pathlib import Path

DATASET = "paultimothymooney/chest-xray-pneumonia/versions/2"

def download_dataset():
    root = Path(kagglehub.dataset_download(DATASET))
    required = [(split, label) for split in ("train", "val", "test")
                for label in ("NORMAL", "PNEUMONIA")]
    for path in (root / "chest_xray", root):
        if all((path / split / label).is_dir() for split, label in required):
            print(f"Dataset path: {path}")
            return path
    raise FileNotFoundError(f"Expected dataset structure not found in {root}")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    download_dataset()
