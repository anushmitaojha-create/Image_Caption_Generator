"""
Prepare Flickr8k files for image_caption_generator.py.

The training script expects:
    project/
        images/
        captions.txt

The output captions.txt must be pipe-separated and contain:
    image_name|caption_text

Examples:
    python prepare_dataset.py --images-source "D:/Flickr8k/Images" \
        --captions-source "D:/Flickr8k/captions.txt"

It also supports Flickr8k.token.txt files containing:
    image_name#0<TAB>caption text
"""

import argparse
import csv
import shutil
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_caption_file(captions_path):
    rows = []

    with captions_path.open("r", encoding="utf-8-sig", errors="replace") as file:
        for line_number, raw_line in enumerate(file, start=1):
            line = raw_line.strip()
            if not line:
                continue

            if "|" in line:
                parts = line.split("|", 1)
            elif "\t" in line:
                parts = line.split("\t", 1)
            else:
                parts = next(csv.reader([line]))

            if len(parts) < 2:
                continue

            image_name = parts[0].strip()
            caption = parts[1].strip()

            if line_number == 1:
                first = image_name.lower()
                second = caption.lower()
                if first in {"image", "image_name", "filename"} and second in {
                    "caption", "caption_text", "comment"
                }:
                    continue

            # Flickr8k.token.txt names each caption as image.jpg#0.
            image_name = image_name.split("#", 1)[0].strip()

            if image_name and caption:
                rows.append((image_name, caption))

    if not rows:
        raise ValueError(
            "No image-caption rows were found. Check the captions file format."
        )

    return rows


def main():
    parser = argparse.ArgumentParser(
        description="Convert a Flickr8k dataset into the format used by the training script."
    )
    parser.add_argument(
        "--images-source",
        required=True,
        type=Path,
        help="Folder containing the original image files.",
    )
    parser.add_argument(
        "--captions-source",
        required=True,
        type=Path,
        help="Original captions file (CSV, pipe-separated, TSV or Flickr8k.token.txt).",
    )
    parser.add_argument(
        "--project-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Project folder where images/ and captions.txt will be created.",
    )
    args = parser.parse_args()

    images_source = args.images_source.resolve()
    captions_source = args.captions_source.resolve()
    project_dir = args.project_dir.resolve()

    if not images_source.is_dir():
        raise FileNotFoundError(f"Image folder not found: {images_source}")
    if not captions_source.is_file():
        raise FileNotFoundError(f"Captions file not found: {captions_source}")

    output_images = project_dir / "images"
    output_images.mkdir(parents=True, exist_ok=True)

    image_paths = [
        path for path in images_source.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    if not image_paths:
        raise ValueError(f"No supported image files found in {images_source}")

    copied = 0
    for source_path in image_paths:
        destination = output_images / source_path.name
        if not destination.exists():
            shutil.copy2(source_path, destination)
            copied += 1

    caption_rows = parse_caption_file(captions_source)
    output_captions = project_dir / "captions.txt"

    with output_captions.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, delimiter="|", quoting=csv.QUOTE_MINIMAL)
        writer.writerow(["image_name", "caption_text"])
        writer.writerows(caption_rows)

    available_names = {path.name for path in output_images.iterdir() if path.is_file()}
    matched_rows = sum(1 for image_name, _ in caption_rows if image_name in available_names)

    print("Dataset preparation completed.")
    print(f"Images found in source: {len(image_paths)}")
    print(f"New images copied: {copied}")
    print(f"Caption rows parsed: {len(caption_rows)}")
    print(f"Caption rows matching available images: {matched_rows}")
    print(f"Image folder: {output_images}")
    print(f"Caption file: {output_captions}")

    if matched_rows == 0:
        print(
            "WARNING: No caption filenames matched the copied image filenames. "
            "Check whether the captions file and image folder belong to the same dataset."
        )


if __name__ == "__main__":
    main()
