"""Prepare a square RGB image and its banana mask."""
import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage
from inventory import ROOT

try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass


def prepare(path, white_balance=False):
    with Image.open(path) as original:
        image = ImageOps.exif_transpose(original).convert('RGB')
    if white_balance:
        pixels = np.asarray(image, dtype=float)
        border = np.concatenate([pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]])
        reference = np.maximum(np.median(border, axis=0), 1)
        image = Image.fromarray(np.uint8(np.clip(pixels * (255 / reference), 0, 255)))
    image = ImageOps.pad(image, (224, 224), method=Image.Resampling.BILINEAR, color='white')
    rgb = np.asarray(image)
    mask = rgb.min(axis=2) < 215
    mask = ndimage.binary_opening(mask, structure=np.ones((3, 3)))
    mask = ndimage.binary_closing(mask, structure=np.ones((5, 5)))
    blobs, count = ndimage.label(mask)
    if not count:
        raise ValueError(f'No foreground found in {path}')
    largest = np.bincount(blobs.ravel())[1:].argmax() + 1
    mask = ndimage.binary_fill_holes(blobs == largest)
    return Image.fromarray(np.where(mask[:, :, None], rgb, 255)), mask


if __name__ == '__main__':
    import pandas as pd
    import matplotlib.pyplot as plt
    data = pd.read_csv(ROOT / 'data/dataset.csv').query("split == 'train'")
    fig, axes = plt.subplots(3, 6, figsize=(14, 7))
    for label, group in data.groupby('label'):
        for i, row in enumerate(group.sample(3, random_state=42).itertuples()):
            path = ROOT / row.filepath
            with Image.open(path) as original:
                axes[label, 2*i].imshow(original)
            axes[label, 2*i+1].imshow(prepare(path, True)[0])
            axes[label, 2*i].set_title(row.label_name)
            axes[label, 2*i+1].set_title('WB + mask')
    for ax in axes.flat:
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(ROOT / 'outputs/figures/preprocessing.png')