"""Export MobileNetV2 (cnn.pt and cnn_wb.pt) to Core ML .mlpackage with exact Grad-CAM maps.

Each Core ML model accepts a 224x224 RGB image (pixel values 0..255) and outputs:
  - logits:   (1, 3) raw class logits for [unripe, semi-ripe, ripe]
  - cam_maps: (1, 3, 7, 7) ReLU-activated Grad-CAM feature maps per class

Because MobileNetV2 uses Global Average Pooling followed by a single Linear layer,
the Grad-CAM channel weights equal the Linear classifier weight rows (up to 1/49),
making cam_maps mathematically identical to backpropagating logits[c] to features[-1].
"""
import sys
from pathlib import Path

import coremltools as ct
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cnn import network
from gradcam import explain
from preprocess import ROOT, prepare


class MobileNetV2WithGradCAM(nn.Module):
    def __init__(self, base_model: nn.Module):
        super().__init__()
        self.features = base_model.features
        self.classifier = base_model.classifier
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )
        # Linear(1280, 3) weight reshaped to (3, 1280, 1, 1) for 1x1 conv Grad-CAM.
        weight = base_model.classifier[1].weight.detach().clone().view(3, 1280, 1, 1)
        self.register_buffer("cam_weight", weight)

    def forward(self, image_rgb_0_255: torch.Tensor):
        x = (image_rgb_0_255 / 255.0 - self.mean) / self.std
        feat = self.features(x)
        pooled = feat.mean(dim=(2, 3))
        logits = self.classifier(pooled)
        cam_maps = F.relu(F.conv2d(feat, self.cam_weight))
        return logits, cam_maps


def export_one(white_balance: bool, out_path: Path):
    suffix = "_wb" if white_balance else ""
    ckpt = ROOT / f"outputs/models/cnn{suffix}.pt"
    base = network(pretrained=False)
    base.load_state_dict(torch.load(ckpt, weights_only=True))
    base.eval()

    wrapped = MobileNetV2WithGradCAM(base).eval()
    example_input = torch.zeros(1, 3, 224, 224)
    traced = torch.jit.trace(wrapped, example_input)

    mlmodel = ct.convert(
        traced,
        inputs=[
            ct.ImageType(
                name="image",
                shape=(1, 3, 224, 224),
                color_layout=ct.colorlayout.RGB,
                scale=1.0,
            )
        ],
        outputs=[
            ct.TensorType(name="logits"),
            ct.TensorType(name="cam_maps"),
        ],
        minimum_deployment_target=ct.target.iOS16,
    )
    mlmodel.short_description = (
        f"PeelCheck MobileNetV2 + Grad-CAM (white_balance={white_balance})"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mlmodel.save(str(out_path))
    print(f"Exported {out_path.relative_to(ROOT)}")


def verify_one(white_balance: bool, mlpackage_path: Path, sample_image: Path):
    res_pt = explain(sample_image, white_balance=white_balance)
    model_input, _ = prepare(sample_image, white_balance=white_balance)

    mlmodel = ct.models.MLModel(str(mlpackage_path))
    pred = mlmodel.predict({"image": model_input})

    logits = np.asarray(pred["logits"]).reshape(3)
    exp = np.exp(logits - logits.max())
    probs_ct = exp / exp.sum()
    prob_diff = float(np.max(np.abs(probs_ct - res_pt["probabilities"])))

    pred_idx = int(probs_ct.argmax())
    cam_7x7 = torch.from_numpy(np.asarray(pred["cam_maps"])[0, pred_idx][None, None, :, :]).float()
    cam_224 = F.interpolate(cam_7x7, size=(224, 224), mode="bilinear", align_corners=False)[0, 0].numpy()
    cam_224 = cam_224 / max(float(cam_224.max()), 1e-12)
    cam_diff = float(np.max(np.abs(cam_224 - res_pt["heatmap"])))

    print(
        f"Verify WB={white_balance}: probs={np.round(probs_ct, 4).tolist()} "
        f"| max_prob_diff={prob_diff:.2e} | max_cam_diff={cam_diff:.2e}"
    )


def main():
    ios_dir = ROOT / "ios/PeelCheck/PeelCheck"
    no_wb_path = ios_dir / "PeelCheckCNN.mlpackage"
    wb_path = ios_dir / "PeelCheckCNN_WB.mlpackage"

    export_one(False, no_wb_path)
    export_one(True, wb_path)

    sample = ROOT / "data/public_subset/unripe/Green_100.jpg"
    verify_one(False, no_wb_path, sample)
    verify_one(True, wb_path, sample)


if __name__ == "__main__":
    main()
