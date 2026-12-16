"""Evaluate saved SVM, Random Forest, and MobileNetV2 models on own test photos (data/own/).

Own photos are strictly test-only and are never used for training.
Expected filename pattern: <INITIALS>-<U|S|R><NUMBER>_<VIEW>.<jpg|jpeg|png>
Example: AK-U1_03.jpg -> banana_id='AK-U1', label=0 ('unripe')
Files that do not match this pattern are listed and skipped.
"""
import argparse
import re
from collections import Counter
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
)

from baselines import NAMES
from cnn import NORMALIZE, network
from inventory import CLASSES, ROOT
from preprocess import prepare

OWN_PATTERN = re.compile(r"([A-Z]+-([USR])\d+)_\d+\.(?:jpe?g|png|heic|heif)", re.I)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".heic", ".heif"}
LABEL_NAMES = [c[2] for c in CLASSES]
STAGE_TO_LABEL = {"U": 0, "S": 1, "R": 2}


def scan_own_folder(own_dir: Path):
    """Return (valid_records, skipped_filenames) for images in own_dir."""
    records = []
    skipped = []
    if not own_dir.is_dir():
        return records, skipped

    for path in sorted(own_dir.iterdir()):
        if path.name.startswith(".") or not path.is_file():
            continue
        match = OWN_PATTERN.fullmatch(path.name)
        if not match:
            skipped.append(path.name)
            continue
        try:
            with Image.open(path) as img:
                img.load()
        except (OSError, ValueError) as error:
            print(f"Skipped unreadable image: {path.name} ({error})")
            skipped.append(path.name)
            continue
        stage = match.group(2).upper()
        label = STAGE_TO_LABEL[stage]
        records.append({
            "filename": path.name,
            "path": path,
            "banana_id": match.group(1).upper(),
            "true_label": label,
            "true_label_name": LABEL_NAMES[label],
        })
    return records, skipped


def foreground_features(image: Image.Image, mask: np.ndarray) -> np.ndarray:
    """Compute the same 13 foreground RGB/HSV features as src/baselines.py."""
    pixels = np.column_stack(
        (np.asarray(image)[mask], np.asarray(image.convert("HSV"))[mask])
    )
    return np.r_[pixels.mean(axis=0), pixels.std(axis=0), (pixels[:, 5] < 80).mean()]


def majority_vote(labels) -> int:
    """Deterministic majority vote: highest count, ties broken by lowest class id."""
    counts = Counter(int(v) for v in labels)
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0][0]


def save_wrong_predictions_grid(wrong_items, out_path: Path):
    """Save a figure grid of wrong predictions: original, model input, predicted vs true."""
    if not wrong_items:
        return
    n = len(wrong_items)
    fig, axes = plt.subplots(n, 2, figsize=(7, 3.2 * n), squeeze=False)
    for row_idx, item in enumerate(wrong_items):
        with Image.open(item["path"]) as orig:
            axes[row_idx, 0].imshow(ImageOps.exif_transpose(orig).convert("RGB"))
        axes[row_idx, 0].set_title(
            f"{item['model'].upper()} | {item['filename']}\nTrue: {item['true_name']}"
        )
        axes[row_idx, 1].imshow(item["model_input"])
        axes[row_idx, 1].set_title(
            f"Model input\nPred: {item['pred_name']}"
        )
        axes[row_idx, 0].axis("off")
        axes[row_idx, 1].axis("off")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def report_metrics(y_true, y_pred, level: str, model_name: str, ax=None):
    acc = accuracy_score(y_true, y_pred)
    rep = classification_report(
        y_true, y_pred, labels=[0, 1, 2], target_names=LABEL_NAMES,
        output_dict=True, zero_division=0,
    )
    print(f"\n[{level}] {model_name.upper()} — accuracy: {acc:.1%} ({int(round(acc * len(y_true)))}/{len(y_true)})")
    print(f"  {'Class':<12} {'Precision':>9} {'Recall':>9} {'F1':>9} {'Support':>9}")
    for cls in LABEL_NAMES:
        row = rep[cls]
        print(
            f"  {cls:<12} {row['precision']:>9.3f} {row['recall']:>9.3f} "
            f"{row['f1-score']:>9.3f} {int(row['support']):>9d}"
        )
    if ax is not None:
        ConfusionMatrixDisplay.from_predictions(
            y_true, y_pred, labels=[0, 1, 2], display_labels=LABEL_NAMES,
            ax=ax, cmap="Blues", colorbar=False,
        )
        ax.set_title(f"{model_name.upper()} ({level})")
    return acc, rep["macro avg"]["f1-score"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--own-dir", type=Path, default=ROOT / "data/own",
        help="Folder containing own test photos (default: data/own)",
    )
    parser.add_argument(
        "--white-balance", action="store_true",
        help="Use white-balance preprocessing and *_wb saved models (default: False, matching predict.py)",
    )
    parser.add_argument(
        "--output-csv", type=Path, default=ROOT / "outputs/own_test_predictions.csv",
    )
    parser.add_argument(
        "--wrong-grid", type=Path, default=ROOT / "outputs/figures/own_wrong_predictions.png",
    )
    parser.add_argument(
        "--confusion-fig", type=Path, default=ROOT / "outputs/figures/confusion_own_test.png",
    )
    args = parser.parse_args()

    records, skipped = scan_own_folder(args.own_dir)
    if skipped:
        print(f"Skipped {len(skipped)} non-matching/unreadable file(s) in {args.own_dir}:")
        for name in skipped:
            print(f"  - {name}")
    if not records:
        print(f"No valid own test photos found in {args.own_dir}. Own test evaluation is UNVERIFIED.")
        return

    wb = args.white_balance
    suffix = "_wb" if wb else ""
    torch.set_num_threads(2)

    svm = joblib.load(ROOT / f"outputs/models/svm{suffix}.joblib")
    forest = joblib.load(ROOT / f"outputs/models/forest{suffix}.joblib")
    cnn = network(pretrained=False)
    cnn.load_state_dict(torch.load(ROOT / f"outputs/models/cnn{suffix}.pt", weights_only=True))
    cnn.eval()

    feature_cols = [name + suffix for name in NAMES]
    rows_out = []
    model_inputs = []

    for rec in records:
        image, mask = prepare(rec["path"], white_balance=wb)
        model_inputs.append(image)
        feats = pd.DataFrame([foreground_features(image, mask)], columns=feature_cols)
        svm_pred = int(svm.predict(feats)[0])
        rf_pred = int(forest.predict(feats)[0])
        with torch.no_grad():
            probs = cnn(NORMALIZE(image).unsqueeze(0)).softmax(dim=1)[0].numpy()
        cnn_pred = int(probs.argmax())
        rows_out.append({
            "filename": rec["filename"],
            "banana_id": rec["banana_id"],
            "true_label": rec["true_label"],
            "true_label_name": rec["true_label_name"],
            "svm_pred": svm_pred,
            "svm_pred_name": LABEL_NAMES[svm_pred],
            "forest_pred": rf_pred,
            "forest_pred_name": LABEL_NAMES[rf_pred],
            "cnn_pred": cnn_pred,
            "cnn_pred_name": LABEL_NAMES[cnn_pred],
            "cnn_prob_unripe": float(probs[0]),
            "cnn_prob_semi_ripe": float(probs[1]),
            "cnn_prob_ripe": float(probs[2]),
        })

    df = pd.DataFrame(rows_out)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output_csv, index=False)
    print(f"Saved {len(df)} prediction(s) to {args.output_csv} (white_balance={wb})")

    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    own_img_acc = {}
    own_banana_acc = {}
    banana_df = df.groupby("banana_id", sort=True).agg(
        true_label=("true_label", "first"),
        svm_pred=("svm_pred", majority_vote),
        forest_pred=("forest_pred", majority_vote),
        cnn_pred=("cnn_pred", majority_vote),
    ).reset_index()

    wrong_items = []
    for col, model_key in enumerate(["svm", "forest", "cnn"]):
        pred_col = f"{model_key}_pred"
        img_acc, _ = report_metrics(df["true_label"], df[pred_col], "image", model_key, ax=axes[0, col])
        ban_acc, _ = report_metrics(banana_df["true_label"], banana_df[pred_col], "banana", model_key, ax=axes[1, col])
        own_img_acc[model_key] = img_acc
        own_banana_acc[model_key] = ban_acc
        for idx, row in df.iterrows():
            if int(row[pred_col]) != int(row["true_label"]):
                wrong_items.append({
                    "model": model_key,
                    "filename": row["filename"],
                    "path": records[idx]["path"],
                    "model_input": model_inputs[idx],
                    "true_name": LABEL_NAMES[int(row["true_label"])],
                    "pred_name": LABEL_NAMES[int(row[pred_col])],
                })

    fig.tight_layout()
    args.confusion_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.confusion_fig, dpi=150)
    plt.close(fig)

    if wrong_items:
        save_wrong_predictions_grid(wrong_items, args.wrong_grid)
        print(f"\nSaved wrong-prediction grid ({len(wrong_items)} error(s)) to {args.wrong_grid}")
    else:
        print("\nNo wrong predictions to plot.")

    comp_path = ROOT / "outputs/comparison.csv"
    print(f"\nPublic validation vs Own-test accuracy (white_balance={wb}):")
    print(f"  {'Model':<8} {'Public Val':>12} {'Own (Image)':>13} {'Own (Banana)':>14} {'Gap (Img)':>11}")
    pub_map = {}
    if comp_path.is_file():
        comp = pd.read_csv(comp_path)
        for row in comp[(comp.split == "validation") & (comp.white_balance == wb)].itertuples():
            pub_map[row.model] = float(row.accuracy)
    for model_key in ["svm", "forest", "cnn"]:
        pub_acc = pub_map.get(model_key)
        img_acc = own_img_acc[model_key]
        ban_acc = own_banana_acc[model_key]
        if pub_acc is not None:
            gap = pub_acc - img_acc
            print(f"  {model_key.upper():<8} {pub_acc:>11.1%} {img_acc:>12.1%} {ban_acc:>13.1%} {gap:>+10.1%}")
        else:
            print(f"  {model_key.upper():<8} {'N/A':>12} {img_acc:>12.1%} {ban_acc:>13.1%} {'N/A':>11}")


if __name__ == "__main__":
    main()
