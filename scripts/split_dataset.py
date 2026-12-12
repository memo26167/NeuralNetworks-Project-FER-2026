"""Group-aware splitting."""

import argparse
import hashlib
import re
import shutil
from fractions import Fraction
from math import lcm
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from tqdm.auto import tqdm

LABELS = ("NORMAL", "PNEUMONIA")
SPLITS = ("train", "val", "test")
EXTENSIONS = {".jpg", ".jpeg", ".png"}


def filename_key(name):
    """Extract (potential) patient identifier from filenames."""
    match = re.match(r"^(person\d+)_|^((?:NORMAL2-)?IM-\d+)-", name, re.I)
    return (match.group(1) or match.group(2)).lower() if match else None


def pixel_hash(im):
    """Identify images with identical grayscale pixels."""
    return hashlib.sha256(str(im.size).encode() + im.tobytes()).hexdigest()


def scan_dataset(root):
    rows, unreadable = [], []

    for split in SPLITS:
        for label in LABELS:
            folder = root / split / label
            if not folder.is_dir():
                continue

            for path in tqdm(sorted(folder.iterdir()), desc=f"Scanning {split}/{label}", leave=False):
                if not path.is_file() or path.name.startswith(".") or path.suffix.lower() not in EXTENSIONS:
                    continue

                relative = path.relative_to(root).as_posix()
                try:
                    with Image.open(path) as im:
                        gray = im.convert("L")
                        row = {
                            "relative_path": relative,
                            "label": label,
                            "filename_key": filename_key(path.name),
                            "pixel_hash": pixel_hash(gray),
                        }
                    rows.append(row)
                except (OSError, ValueError) as error:
                    unreadable.append({"relative_path": relative, "label": label, "reason": str(error)})

    return pd.DataFrame(rows), pd.DataFrame(unreadable, columns=["relative_path", "label", "reason"])


class Groups:
    """Union-find: combine related images into connected groups."""

    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, x):
        while x != self.parent[x]:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def join(self, a, b):
        a = self.find(a)
        b = self.find(b)
        self.parent[max(a, b)] = min(a, b)


def group_images(df):
    """Link matching patient identifiers and identical grayscale pixels."""
    df = df.reset_index(drop=True)
    groups = Groups(len(df))

    for column in ("filename_key", "pixel_hash"):
        for indices in df.groupby(column).groups.values():
            first, *remaining = indices
            for index in remaining:
                groups.join(first, index)

    df["group"] = [f"g{groups.find(i):06d}" for i in df.index]
    return df


def filter_images(df):
    """Exclude label conflicts and exact duplicates from the pooled dataset."""
    df["status"] = "candidate"
    df["split"] = ""
    df["output_path"] = ""

    conflicts = df.groupby("pixel_hash")["label"].transform("nunique").gt(1)
    df.loc[conflicts, "status"] = "conflicting_labels"

    candidates = df[df["status"].eq("candidate")]
    df.loc[candidates.index[candidates.duplicated("pixel_hash")], "status"] = "duplicate_image"
    return df


def assign_splits(df, validation_fraction, test_fraction, seed):
    """Allocate stratified, non-overlapping group folds to train, val, and test."""
    available = df[df["status"].eq("candidate")]

    # Use exact decimal fractions to avoid floating-point rounding errors.
    val = Fraction(str(validation_fraction))
    test = Fraction(str(test_fraction))
    fractions = (1 - val - test, val, test)
    n_splits = lcm(*(f.denominator for f in fractions))
    fold_counts = [int(f * n_splits) for f in fractions]

    if n_splits > available["group"].nunique():
        raise ValueError(f"{n_splits} folds exceed the number of available groups. Choose simpler partition fractions.")

    fold_partitions = np.repeat(SPLITS, fold_counts)
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    for split, (_, indices) in zip(
        fold_partitions,
        splitter.split(available, y=available["label"], groups=available["group"])
    ):
        df.loc[available.index[indices], "split"] = split

    df.loc[available.index, "status"] = "selected"
    return df


def export_images(df, root, out):
    """Copy original files under unique pixel-hash filenames."""
    selected = df[df["status"].eq("selected")]

    for row in tqdm(selected.itertuples(), total=len(selected), desc="Copying original images", leave=False):
        source = root / row.relative_path
        relative = Path(row.split) / row.label / (row.pixel_hash + source.suffix.lower())
        destination = out / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        df.at[row.Index, "output_path"] = relative.as_posix()

    return df


def prepare(dataset_path, output="chest_xray_split", validation_fraction=0.15, seed=42,
            test_fraction=0.15):
    """Validation and test fractions are relative to the entire cleaned dataset."""
    root, out = Path(dataset_path).resolve(), Path(output).resolve()

    if not (validation_fraction > 0 and test_fraction > 0 and validation_fraction + test_fraction < 1):
        raise ValueError("Validation and test fractions must be positive and sum to less than 1")
    if out == root or root in out.parents:
        raise ValueError("Output must be outside original dataset")

    for split in ("train", "test"):
        for label in LABELS:
            if not (root / split / label).is_dir():
                raise FileNotFoundError(root / split / label)

    if out.exists():
        if (out / "audit.csv").is_file():
            print("Dataset already split. Skipping splitting.")
            return out

    raise ValueError("Output directory exists but splitting is incomplete.")

    df, unreadable = scan_dataset(root)
    if df.empty:
        raise ValueError("No readable images found")

    df = group_images(df)
    df = filter_images(df)
    df = assign_splits(df, validation_fraction, test_fraction, seed)
    out.mkdir(parents=True, exist_ok=False)
    df = export_images(df, root, out)
    selected = df[df["status"].eq("selected")]
    # One audit file for both selected and excluded images.
    audit = pd.concat([df, unreadable.assign(status="unreadable")], ignore_index=True)
    columns = ["relative_path", "label", "group", "status", "split", "output_path", "reason"]
    audit[columns].to_csv(out / "audit.csv", index=False)
    counts = pd.crosstab(selected["split"], selected["label"]).reindex(
        index=SPLITS, columns=LABELS, fill_value=0
    )
    print(counts)
    print(f"Excluded: {len(df) - len(selected)} | Unreadable: {len(unreadable)}")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_path")
    parser.add_argument("--output", default="chest_xray_split")
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    prepare(**vars(parser.parse_args()))