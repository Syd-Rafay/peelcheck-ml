"""Offline prediction with the saved no-white-balance MobileNetV2."""
import argparse
import math
from pathlib import Path
import sys
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))
from cnn import network, NORMALIZE
from inventory import CLASSES
from preprocess import ROOT, prepare

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.heic', '.heif'}


def load_model():
    torch.set_num_threads(2)
    model = network(pretrained=False)  # No weight download: load the complete trained state locally.
    model.load_state_dict(torch.load(ROOT / 'outputs/models/cnn.pt', weights_only=True))
    model.eval()
    return model


def predict_one(model, image_path: Path):
    image, _ = prepare(image_path)
    with torch.no_grad():
        scores = model(NORMALIZE(image).unsqueeze(0)).softmax(dim=1)[0]
    return image, scores.numpy()


def predict_folder(model, folder: Path, save_path: Path):
    names = [c[2] for c in CLASSES]
    paths = sorted(
        p for p in folder.iterdir()
        if p.is_file() and not p.name.startswith('.') and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not paths:
        print(f'No images found in {folder}')
        return

    results = []
    print(f'{"Filename":<32} {"Predicted":<11} {"Unripe":>8} {"Semi-ripe":>10} {"Ripe":>8}')
    print('-' * 73)
    for path in paths:
        try:
            image, probs = predict_one(model, path)
        except (OSError, ValueError) as error:
            print(f'Skipped {path.name}: {error}')
            continue
        best = int(probs.argmax())
        print(f'{path.name:<32} {names[best]:<11} {probs[0]:>7.1%} {probs[1]:>9.1%} {probs[2]:>7.1%}')
        results.append((path, image, names[best], probs))

    if not results:
        print('No readable images to plot.')
        return

    cols = min(4, len(results))
    rows = math.ceil(len(results) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 3.6 * rows), squeeze=False)
    for idx, (path, _, pred_name, probs) in enumerate(results):
        ax = axes[idx // cols, idx % cols]
        with Image.open(path) as original:
            ax.imshow(ImageOps.exif_transpose(original).convert('RGB'))
        ax.set_title(f'{path.name}\n{pred_name} ({probs.max():.1%})', fontsize=9)
        ax.axis('off')
    for idx in range(len(results), rows * cols):
        axes[idx // cols, idx % cols].axis('off')
    fig.suptitle('Offline MobileNetV2 predictions (softmax confidence, not calibrated)', fontsize=11)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f'\nSaved summary figure to {save_path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path, nargs='?', help='Path to a single image')
    parser.add_argument('--folder', type=Path, help='Predict every image in a folder and save a summary figure')
    parser.add_argument('--save', type=Path, help='Save the figure instead of opening a window')
    args = parser.parse_args()

    if bool(args.image) == bool(args.folder):
        parser.error('Provide either a single image path or --folder PATH.')

    model = load_model()
    if args.folder:
        out_path = args.save or (ROOT / 'outputs/figures/folder_predictions.png')
        predict_folder(model, args.folder, out_path)
        return

    image, probs = predict_one(model, args.image)
    names = [c[2] for c in CLASSES]
    best = int(probs.argmax())
    print(f'{names[best]}: {probs[best]:.1%} (softmax confidence, not calibrated)')
    fig, axes = plt.subplots(1, 3, figsize=(10, 4))
    with Image.open(args.image) as original:
        axes[0].imshow(ImageOps.exif_transpose(original))
    axes[0].set_title('Original')
    axes[1].imshow(image)
    axes[1].set_title('Model input')
    for ax in axes[:2]:
        ax.axis('off')
    axes[2].bar(names, probs)
    axes[2].set_ylim(0, 1)
    axes[2].set_title('Class probabilities')
    fig.tight_layout()
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.save)
    else:
        plt.show()


if __name__ == '__main__':
    main()