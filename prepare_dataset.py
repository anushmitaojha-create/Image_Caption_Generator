import argparse
import csv
import shutil
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_caption_file(path):
    rows = []
    with path.open("r", encoding="utf-8-sig", errors="replace") as f:
        for line_no, raw in enumerate(f, 1):
            line = raw.strip()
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
            name, caption = parts[0].strip(), parts[1].strip()
            if line_no == 1 and name.lower() in {"image", "image_name", "filename"}:
                continue
            name = name.split("#", 1)[0].strip()
            if name and caption:
                rows.append((name, caption))
    if not rows:
        raise ValueError("No image-caption rows found. Check the source captions file.")
    return rows


def main():
    parser = argparse.ArgumentParser(description="Prepare Flickr8k for the caption generator.")
    parser.add_argument("--images-source", required=True, type=Path)
    parser.add_argument("--captions-source", required=True, type=Path)
    parser.add_argument("--project-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    if not args.images_source.is_dir():
        raise FileNotFoundError(args.images_source)
    if not args.captions_source.is_file():
        raise FileNotFoundError(args.captions_source)
    output_images = args.project_dir / "images"
    output_images.mkdir(parents=True, exist_ok=True)
    sources = [p for p in args.images_source.iterdir()
               if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
    if not sources:
        raise ValueError("No supported images found in source folder.")
    copied = 0
    for source in sources:
        destination = output_images / source.name
        if not destination.exists():
            shutil.copy2(source, destination)
            copied += 1
    rows = parse_caption_file(args.captions_source)
    output_captions = args.project_dir / "captions.txt"
    with output_captions.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="|", quoting=csv.QUOTE_MINIMAL)
        writer.writerow(["image_name", "caption_text"])
        writer.writerows(rows)
    available = {p.name for p in output_images.iterdir() if p.is_file()}
    matched = sum(name in available for name, _ in rows)
    print("Dataset preparation completed.")
    print(f"Images found: {len(sources)} | New images copied: {copied}")
    print(f"Caption rows: {len(rows)} | Matching rows: {matched}")
    print(f"Images folder: {output_images}")
    print(f"Captions file: {output_captions}")
    if not matched:
        print("WARNING: no caption filenames match the copied images.")


if __name__ == "__main__":
    main()
