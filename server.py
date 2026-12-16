"""Local FastAPI server for the PeelCheck iPhone 8 app.

Runs the existing PyTorch MobileNetV2 model and Grad-CAM via src/gradcam.py:
    .venv/bin/uvicorn server:app --host 0.0.0.0 --port 8000

Endpoints:
    GET  /health   - Liveness check for the iOS app's "Test connection" button.
    POST /predict  - Multipart upload (JPEG/image + white_balance + optional test-set fields).
                     Returns label, 3 probabilities, 224x224 model input PNG,
                     Grad-CAM heatmap PNG, and Grad-CAM overlay PNG (all base64).
"""
import base64
import io
import re
import sys
import tempfile
from pathlib import Path
from typing import Optional

import matplotlib
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from evaluate_own import OWN_PATTERN
from gradcam import LABEL_NAMES, TARGET_LAYER_NAME, explain, load_cnn_model
from preprocess import ROOT

OWN_DIR = ROOT / "data/own"

app = FastAPI(title="PeelCheck Local Server", version="1.0.0")

# Lazy cache of the two MobileNetV2 checkpoints (white_balance False / True).
_MODEL_CACHE = {}


def _get_model(white_balance: bool):
    if white_balance not in _MODEL_CACHE:
        _MODEL_CACHE[white_balance] = load_cnn_model(white_balance=white_balance)
    return _MODEL_CACHE[white_balance]


def _pil_to_base64_png(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _heatmap_to_base64_png(heatmap: np.ndarray) -> str:
    cmap = matplotlib.colormaps["jet"]
    rgb = (cmap(np.clip(heatmap, 0.0, 1.0))[:, :, :3] * 255.0).astype(np.uint8)
    return _pil_to_base64_png(Image.fromarray(rgb))


def _build_own_filename(initials: str, true_stage: str, banana_number: str, view: str) -> str:
    init = initials.strip().upper()
    stage = true_stage.strip().upper()
    num = banana_number.strip()
    vw = view.strip()

    if not re.fullmatch(r"[A-Z]+", init):
        raise HTTPException(status_code=400, detail="Initials must contain letters only (e.g. AK).")
    if stage not in {"U", "S", "R"}:
        raise HTTPException(status_code=400, detail="True stage must be U, S, or R.")
    if not re.fullmatch(r"\d+", num):
        raise HTTPException(status_code=400, detail="Banana number must be digits only (e.g. 1).")
    if not re.fullmatch(r"\d+", vw):
        raise HTTPException(status_code=400, detail="View must be digits only (e.g. 01).")

    view_padded = f"{int(vw):02d}"
    filename = f"{init}-{stage}{int(num)}_{view_padded}.jpg"
    if not OWN_PATTERN.fullmatch(filename):
        raise HTTPException(
            status_code=400,
            detail=f"Constructed filename '{filename}' does not match required pattern.",
        )
    return filename


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": "MobileNetV2",
        "target_layer": TARGET_LAYER_NAME,
        "classes": LABEL_NAMES,
    }


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    white_balance: bool = Form(False),
    initials: Optional[str] = Form(None),
    true_stage: Optional[str] = Form(None),
    banana_number: Optional[str] = Form(None),
    view: Optional[str] = Form(None),
):
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    # Quick validation that bytes are a readable image.
    try:
        with Image.open(io.BytesIO(raw_bytes)) as probe:
            probe.verify()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}")

    # Only save when ALL four test-set fields are non-empty.
    fields = [initials, true_stage, banana_number, view]
    all_present = all(f is not None and f.strip() != "" for f in fields)
    saved_path_str: Optional[str] = None

    if all_present:
        filename = _build_own_filename(initials, true_stage, banana_number, view)
        OWN_DIR.mkdir(parents=True, exist_ok=True)
        dest = OWN_DIR / filename
        if dest.exists():
            raise HTTPException(
                status_code=409,
                detail=f"Refused: '{dest.relative_to(ROOT)}' already exists. Choose a new view number.",
            )
    # Run MobileNetV2 + Grad-CAM via explain() using a temporary file.
    model = _get_model(white_balance=white_balance)
    with tempfile.NamedTemporaryFile(suffix=".jpg") as tmp:
        tmp.write(raw_bytes)
        tmp.flush()
        try:
            result = explain(tmp.name, white_balance=white_balance, model=model)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))
        except RuntimeError as exc:
            raise HTTPException(status_code=500, detail=str(exc))

    # Save original photo only after validation and inference succeed.
    if all_present:
        dest.write_bytes(raw_bytes)
        saved_path_str = dest.relative_to(ROOT).as_posix()

    probs = [float(x) for x in result["probabilities"]]
    label = result["predicted_label"]
    class_index = LABEL_NAMES.index(label)

    return {
        "label": label,
        "class_index": class_index,
        "probabilities": {
            "unripe": probs[0],
            "semi-ripe": probs[1],
            "ripe": probs[2],
        },
        "probabilities_list": probs,
        "confidence": float(max(probs)),
        "white_balance": bool(white_balance),
        "model": "MobileNetV2",
        "target_layer": TARGET_LAYER_NAME,
        "model_input_png_base64": _pil_to_base64_png(result["model_input"]),
        "heatmap_png_base64": _heatmap_to_base64_png(result["heatmap"]),
        "gradcam_overlay_png_base64": _pil_to_base64_png(result["overlay"]),
        "saved_path": saved_path_str,
        "note": "softmax confidence is not calibrated",
    }
