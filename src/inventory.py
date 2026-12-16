"""Verify the copied public banana subset via its manifest; run with .venv/bin/python src/inventory.py."""

import csv
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
SUBSET = ROOT / "data/public_subset"
MANIFEST = ROOT / "data/public_subset_manifest.csv"
CLASSES = [("Green", 0, "unripe"), ("Semi-ripe", 1, "semi-ripe"), ("Ripe", 2, "ripe")]
FIELDS = ["filepath", "source", "banana_id", "label", "label_name", "split"]


def main():
    with MANIFEST.open("r", encoding="utf-8", newline="") as handle:
        manifest_rows = list(csv.DictReader(handle))

    rows = []
    rng = random.Random(42)
    grid = Image.new("RGB", (720, 576), "white")  # Three samples across, one class per row.
    draw = ImageDraw.Draw(grid)
    for folder, label, name in CLASSES:
        images = []
        for entry in sorted(
            (r for r in manifest_rows if r["label_name"] == name),
            key=lambda r: r["new_path"],
        ):
            path = ROOT / entry["new_path"]
            if not path.is_file():
                print(f"Missing subset file: {path}")
                continue
            # Decode every candidate, not just the samples. Report any file we skip.
            try:
                with Image.open(path) as image:
                    image.load()
            except (OSError, ValueError) as error:
                print(f"Skipped unreadable file: {path}: {error}")
                continue
            images.append(path)
            rows.append([path.relative_to(ROOT).as_posix(), "public",
                         entry["banana_id"], int(entry["label"]), name, entry["split"]])

        print(f"public_subset | {label} | {name}: {len(images)}")
        if not images:
            print(f"No readable images in {name}")
        for column, path in enumerate(rng.sample(images, min(3, len(images)))):
            x, y = column * 240, label * 192
            with Image.open(path) as image:
                thumb = ImageOps.exif_transpose(image).convert("RGB")
                thumb.thumbnail((232, 166))
                grid.paste(thumb, (x + (240 - thumb.width) // 2, y))
            draw.text((x + 4, y + 170), f"{name}: {path.name}", fill="black")

    with (ROOT / "data/public_inventory.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(FIELDS)
        writer.writerows(rows)
    grid.save(ROOT / "outputs/figures/inventory_samples.png")


if __name__ == "__main__":
    main()