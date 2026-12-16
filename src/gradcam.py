"""Grad-CAM visual explanations for the saved PyTorch MobileNetV2 model.

MobileNetV2 only (not SVM or Random Forest). Reuses the exact preprocessing and
model loading logic used by predict.py and src/cnn.py.

CLI usage:
    .venv/bin/python src/gradcam.py IMAGE [--white-balance]
Saves a side-by-side PNG (model input, Grad-CAM overlay) to outputs/gradcam/.
"""
import argparse
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from cnn import NORMALIZE, network
from inventory import CLASSES, ROOT
from preprocess import prepare

LABEL_NAMES = [c[2] for c in CLASSES]  # ['unripe', 'semi-ripe', 'ripe']
TARGET_LAYER_NAME = "features[-1] (features.18: Conv2dNormActivation)"


def load_cnn_model(white_balance: bool = False):
    """Load the saved MobileNetV2 checkpoint offline in inference mode."""
    suffix = "_wb" if white_balance else ""
    model_path = ROOT / f"outputs/models/cnn{suffix}.pt"
    torch.set_num_threads(2)
    model = network(pretrained=False)
    model.load_state_dict(torch.load(model_path, weights_only=True))
    model.eval()
    return model


def _make_overlay(model_input: Image.Image, heatmap: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Blend a [0, 1] heatmap over the 224x224 RGB model input image."""
    cmap = matplotlib.colormaps["jet"]
    colored = (cmap(heatmap)[:, :, :3] * 255.0).astype(np.float32)
    base = np.asarray(model_input, dtype=np.float32)
    blended = np.clip((1.0 - alpha) * base + alpha * colored, 0, 255).astype(np.uint8)
    return Image.fromarray(blended)


def explain(image_path, white_balance: bool = False, model=None, alpha: float = 0.45):
    """Run Grad-CAM on the predicted class for a single image.

    Returns a dict containing:
      - predicted_label: str ('unripe', 'semi-ripe', or 'ripe')
      - probabilities: np.ndarray of shape (3,) (softmax probabilities)
      - model_input: 224x224 PIL.Image.Image (preprocessed + masked)
      - heatmap: np.ndarray of shape (224, 224), float32 in [0, 1]
      - overlay: 224x224 PIL.Image.Image (model input blended with heatmap)
      - mask: np.ndarray of shape (224, 224), bool foreground mask
    """
    if model is None:
        model = load_cnn_model(white_balance=white_balance)
    else:
        model.eval()

    model_input, mask = prepare(image_path, white_balance=white_balance)
    x = NORMALIZE(model_input).unsqueeze(0).requires_grad_(True)

    captured = {}

    def _forward_hook(_module, _inputs, output):
        # The backbone is frozen, so retain gradients on this activation tensor
        # via the input tensor having requires_grad_(True).
        output.retain_grad()
        captured["activations"] = output

    target_layer = model.features[-1]
    handle = target_layer.register_forward_hook(_forward_hook)
    try:
        model.zero_grad(set_to_none=True)
        logits = model(x)
        probs = logits.softmax(dim=1)[0].detach().numpy()
        pred_idx = int(probs.argmax())
        logits[0, pred_idx].backward()
    finally:
        handle.remove()

    activations = captured.get("activations")
    if activations is None or activations.grad is None:
        raise RuntimeError(
            f"Grad-CAM failed: gradients were missing at {TARGET_LAYER_NAME}. "
            "Cannot produce a valid heatmap."
        )

    # Channel-wise weights = global average of gradients over spatial dimensions (H, W).
    weights = activations.grad.detach().mean(dim=(2, 3), keepdim=True)
    cam = (weights * activations.detach()).sum(dim=1, keepdim=True)
    cam = F.relu(cam)

    max_val = float(cam.max().item())
    if max_val <= 0.0 or not np.isfinite(max_val):
        raise RuntimeError(
            f"Grad-CAM failed: heatmap at {TARGET_LAYER_NAME} is all zero or non-finite "
            f"(max={max_val}). Refusing to return a blank map."
        )

    cam_resized = F.interpolate(
        cam, size=(224, 224), mode="bilinear", align_corners=False
    )[0, 0].numpy()
    cam_max = float(cam_resized.max())
    if cam_max <= 0.0:
        raise RuntimeError(
            "Grad-CAM failed: resized heatmap is all zero. Refusing to return a blank map."
        )
    heatmap = (cam_resized / cam_max).astype(np.float32)
    overlay = _make_overlay(model_input, heatmap, alpha=alpha)

    return {
        "predicted_label": LABEL_NAMES[pred_idx],
        "probabilities": probs,
        "model_input": model_input,
        "heatmap": heatmap,
        "overlay": overlay,
        "mask": mask,
    }


def mask_intensity_share(heatmap: np.ndarray, mask: np.ndarray):
    """Return (foreground_share, background_share) of total heatmap intensity."""
    total = float(heatmap.sum())
    if total <= 0.0:
        raise RuntimeError("Heatmap total intensity is zero; cannot compute mask share.")
    fg = float(heatmap[mask].sum()) / total
    bg = float(heatmap[~mask].sum()) / total
    return fg, bg


def save_side_by_side(result: dict, out_path: Path, title_prefix: str = ""):
    """Save a side-by-side PNG showing the 224x224 model input and Grad-CAM overlay."""
    label = result["predicted_label"]
    probs = result["probabilities"]
    conf = float(probs.max())

    fig, axes = plt.subplots(1, 2, figsize=(8, 4.2))
    axes[0].imshow(result["model_input"])
    axes[0].set_title("Model input (224x224)")
    axes[0].axis("off")

    axes[1].imshow(result["overlay"])
    axes[1].set_title(f"Grad-CAM overlay\n{label} ({conf:.1%})")
    axes[1].axis("off")

    if title_prefix:
        fig.suptitle(title_prefix, fontsize=11)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Path to an input image")
    parser.add_argument(
        "--white-balance",
        action="store_true",
        help="Use white-balance preprocessing and outputs/models/cnn_wb.pt",
    )
    args = parser.parse_args()

    result = explain(args.image, white_balance=args.white_balance)
    wb_tag = "_wb" if args.white_balance else ""
    out_path = ROOT / "outputs/gradcam" / f"{args.image.stem}{wb_tag}_gradcam.png"
    save_side_by_side(
        result,
        out_path,
        title_prefix=f"{args.image.name} | WB={'On' if args.white_balance else 'Off'}",
    )
    fg_share, bg_share = mask_intensity_share(result["heatmap"], result["mask"])
    probs = result["probabilities"]
    print(
        f"{args.image.name} | pred={result['predicted_label']} "
        f"| probs=[{probs[0]:.4f}, {probs[1]:.4f}, {probs[2]:.4f}] "
        f"| fg={fg_share:.1%} bg={bg_share:.1%} "
        f"| saved={out_path.relative_to(ROOT)}"
    )


if __name__ == "__main__":
    main()
