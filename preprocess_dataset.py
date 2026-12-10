"""Standardize images without changing the directory hierarchy."""

import argparse
from pathlib import Path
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

def prepare(dataset_path, output="chest_xray_clean", size=256):
    root = Path(dataset_path).resolve()
    out = Path(output).resolve()
    if size < 8:
        raise ValueError("size must be at least 8")
    if not root.is_dir():
        raise FileNotFoundError(root)
    if out == root or root in out.parents:
        raise ValueError("Output must be outside input dataset")
    if out.exists():
        raise FileExistsError(out)
    extensions = {".jpg", ".jpeg", ".png"}
    sources = [p for p in sorted(root.rglob("*"))
        if p.is_file() and p.suffix.lower() in extensions
            and not any(part.startswith(".") for part in p.relative_to(root).parts
        )
    ]
    if not sources:
        raise ValueError("No supported images found")

    destinations = [p.relative_to(root).with_suffix(".png") for p in sources]
    if len(set(destinations)) != len(destinations):
        raise ValueError("Output filename collision detected")
    out.mkdir(parents=True, exist_ok=False)
    # Process images.
    processed_count = 0
    failed_count = 0
    for source, relative in tqdm(zip(sources, destinations), total=len(sources), desc="Preprocessing"):
        destination = out / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            with Image.open(source) as im:
                preprocess(im, size).save(destination)
            processed_count += 1
        except (OSError, ValueError) as error:
            failed_count += 1
            tqdm.write(f"Failed to process {source}: {error}")
    print(f"Processed images: {processed_count}")
    print(f"Failed images: {failed_count}")
    if processed_count == 0:
        raise ValueError("No images were successfully processed")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_path")
    parser.add_argument("--output", default="chest_xray_clean")
    parser.add_argument("--size", type=int, default=256)
    prepare(**vars(parser.parse_args()))
