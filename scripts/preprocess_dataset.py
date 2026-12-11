"""Parallel image preprocessing with automatic CPU/CUDA selection."""

import argparse
import os

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from itertools import repeat

import numpy as np
import torch
import torch.nn.functional as F

from PIL import Image
from tqdm.auto import tqdm

def preprocess(im, size=256, device="cpu"):
    """Convert to grayscale, resize, and preserve aspect ratio."""
    width, height = im.size
    scale = size / max(width, height)
    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))
    with torch.inference_mode():
        # Convert to grayscale and transfer to the selected device.
        x = torch.from_numpy(
            np.array(im.convert("L"))
        ).to(device=device, dtype=torch.float32)

        # Add batch and channel dimensions: (N, C, H, W).
        x = x[None, None, :, :]

        # Bicubic interpolation.
        x = F.interpolate(
            x,
            size=(new_height, new_width),
            mode="bicubic",
            align_corners=False,
            antialias=True
        )

        # Calculate padding.
        left = (size - new_width) // 2
        right = size - new_width - left
        top = (size - new_height) // 2
        bottom = size - new_height - top

        x = F.pad(
            x,
            (left, right, top, bottom),
            value=0
        )

        # Convert back to an 8-bit grayscale image.
        x = (
            x[0, 0]
            .round()
            .clamp(0, 255)
            .to(torch.uint8)
            .cpu()
            .numpy()
        )

    return Image.fromarray(x)


def process_image(source, destination, size, device):
    """Process and save a single image."""
    try:
        destination.parent.mkdir(
            parents=True,
            exist_ok=True
        )
        with Image.open(source) as im:
            preprocess(im, size, device).save(
                destination,
                compress_level=1
            )
        return True, None
    except (OSError, ValueError) as error:
        return False, f"{source}: {error}"

def initialize_cpu_worker():
    """Prevent excessive CPU thread oversubscription."""
    torch.set_num_threads(1)

def prepare(
    dataset_path,
    output="chest_xray_clean",
    size=256,
    workers=None,
    device="auto"
):
    root = Path(dataset_path).resolve()
    out = Path(output).resolve()
    # Validate configuration.
    if size < 8:
        raise ValueError("size must be at least 8")
    if not root.is_dir():
        raise FileNotFoundError(root)
    if out == root or root in out.parents:
        raise ValueError("Output must be outside input dataset")
    if device not in ("auto", "cpu", "cuda"):
        raise ValueError("device must be auto, cpu or cuda")
    # Automatic device selection.
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    elif device == "cuda" and not torch.cuda.is_available():
        print("CUDA unavailable. Falling back to CPU.")
        device = "cpu"
    # Select worker count.
    if workers is None:
        workers = min(4, os.cpu_count() or 1) if device == "cuda" else os.cpu_count() or 1
    if workers < 1:
        raise ValueError("workers must be at least 1")
    # Discover images.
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

    print(f"Using device: {device}")
    print(f"Using {workers} workers")

    # CPU multiprocessing or GPU multithreading.
    if device == "cuda":
        executor = ThreadPoolExecutor(
            max_workers=workers
        )
    else:
        executor = ProcessPoolExecutor(max_workers=workers, initializer=initialize_cpu_worker)

    with executor:
        results = executor.map(
            process_image,
            sources,
            destinations,
            repeat(size),
            repeat(device),
            chunksize=8
        )

        for success, error in tqdm(
            results,
            total=len(sources),
            desc=f"Preprocessing ({device})",
            unit="image"
        ):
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
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    prepare(**vars(parser.parse_args()))
