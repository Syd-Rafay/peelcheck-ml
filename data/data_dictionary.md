### Public subset and manifest

`public_subset_manifest.csv` maps each of the 135 selected public images from its original path to its copied location under `data/public_subset/{unripe,semi-ripe,ripe}/`, along with its class label, group ID, and split. `public_inventory.csv` verifies those 135 copied subset files. `dataset.csv` is the working table: the 135-image public subset (paths inside `data/public_subset/`) plus any own test images and the derived features. The original `Banana Ripeness Detection Dataset` folder is left untouched; the original published dataset name, author, license, and URL are **UNVERIFIED**. `Overripe` is excluded. No own photos were supplied.

| Column | Meaning |
| --- | --- |
| `filepath` | Image path relative to the project root (inside `data/public_subset/` or `data/own/`). |
| `source` | Image origin. All current rows are `public`; `own` is reserved for self-collected images. |
| `banana_id` | After splitting, `public-NNNN` denotes a connected group of near-matching 64-bit perceptual hashes (distance ≤6), not a verified physical banana. Own images use the uppercase filename prefix, e.g. `AK-U1`. |
| `label` | Integer derived from the source folder: `Green` → 0, `Semi-ripe` → 1, `Ripe` → 2. |
| `label_name` | Human-readable label: `unripe`, `semi-ripe`, or `ripe`, respectively. |
| `split` | `train` or `validation` for entire public groups; `test` reserved for own photos. |
| `{R,G,B,H,S,V}_mean` | Arithmetic mean of each channel over foreground pixels; Pillow channel scale 0–255, including hue. |
| `{R,G,B,H,S,V}_std` | Population standard deviation of each foreground channel, on the same scale. |
| `dark_fraction` | Fraction of foreground pixels with V below 80, from 0 to 1. |
| `*_wb` | The same 13 features after border-based white balance and remasking. Unsuffixed features use no white balance. |

To rebuild from the copied subset, run `src/inventory.py`, `src/split.py`, then `src/baselines.py` with `.venv/bin/python`. Splitting resets the working table before features are added. Perceptual-hash grouping, seed-42 subsampling, and the group split were originally run on the full public set before copying the subset into `data/public_subset/`.