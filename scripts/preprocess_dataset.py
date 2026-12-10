"""Parallel image preprocessing preserving directory hierarchy."""

import argparse
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from PIL import Image, ImageOps
from tqdm.auto import tqdm

def preprocess(im, size=256):
    """Convert to grayscale, resize, and preserve aspect ratio."""
    return ImageOps.pad(
        im.convert("L"),
        (size, size),
        method=Image.Resampling.LANCZOS,
        color=0
    )

def process_image(source, destination, size):
    """Process and save a single image."""
    try:
        destination.parent.mkdir(
            parents=True,
            exist_ok=True
        )
        with Image.open(source) as im:
            preprocess(im, size).save(
                destination,
                compress_level=1
            )
        return True, None
    except (OSError, ValueError) as error:
        return False, f"{source}: {error}"

def prepare(dataset_path, output="chest_xray_clean", size=256, workers=None ):
    root = Path(dataset_path).resolve()
    out = Path(output).resolve()
    if size < 8:
        raise ValueError("size must be at least 8")
    if not root.is_dir():
        raise FileNotFoundError(root)
    if out == root or root in out.parents:
        raise ValueError("Output must be outside input dataset")
    if workers is None:
        workers = os.cpu_count() or 1
    if workers < 1:
        raise ValueError("workers must be at least 1")
    extensions = {".jpg", ".jpeg", ".png"}
    sources = [
        p
        for split in ("train", "val", "test")
        for p in sorted((root / split).rglob("*"))
        if p.is_file()
        and p.suffix.lower() in extensions
        and not any(
            part.startswith(".")
            for part in p.relative_to(root).parts
        )
    ]

    if not sources:
        raise ValueError("No supported images found")

    destinations = [out / p.relative_to(root).with_suffix(".png") for p in sources]
    if len(set(destinations)) != len(destinations):
        raise ValueError("Output filename collision detected")
    if out.exists():
        if all(p.is_file() for p in destinations):
            print(f"Dataset already preprocessed: {len(destinations)} images")
            print("Skipping preprocessing.")
            return

        raise ValueError(
            "Output directory exists but preprocessing is incomplete."
        )
    out.mkdir(parents=True, exist_ok=False)
    # Process images.
    processed_count = 0
    failed_count = 0
    print(f"Using {workers} workers")
    # Parallel processing.
    with ProcessPoolExecutor(max_workers=workers) as executor:
        results = executor.map(process_image, sources, destinations, repeat(size), chunksize=8)
        for success, error in tqdm(results, total=len(sources), desc="Preprocessing", unit="image" ):
            if success:
                processed_count += 1
            else:
                failed_count += 1
                tqdm.write(error)
    print(f"Processed images: {processed_count}")
    print(f"Failed images: {failed_count}")
    if processed_count == 0:
        raise ValueError("No images were successfully processed")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_path")
    parser.add_argument("--output", default="chest_xray_clean")
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=None)
    prepare(**vars(parser.parse_args()))
