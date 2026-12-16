"""Single-page local Streamlit demo app for banana ripeness classification.

Run locally with:
    .venv/bin/streamlit run app.py --server.address localhost

This app reuses the existing preprocessing and model code from src/ and predict.py.
Uploaded or captured photos are never used for training and are not saved unless
you explicitly press a Save button.
"""
import io
import sys
import tempfile
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageOps, UnidentifiedImageError

# Make existing project modules importable without duplicating logic.
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from baselines import NAMES
from cnn import NORMALIZE, network
from evaluate_own import OWN_PATTERN, foreground_features
from gradcam import explain as gradcam_explain
from inventory import CLASSES
from preprocess import ROOT, prepare

LABEL_NAMES = [c[2] for c in CLASSES]  # ['unripe', 'semi-ripe', 'ripe']
MIN_FOREGROUND_FRACTION = 0.01  # Treat mask < 1% of image area as "No banana found".
OWN_DIR = ROOT / "data/own"


@st.cache_resource
def load_cnn(white_balance: bool):
    """Load the saved MobileNetV2 state dict from disk (offline, no download)."""
    suffix = "_wb" if white_balance else ""
    torch.set_num_threads(2)
    model = network(pretrained=False)
    model.load_state_dict(
        torch.load(ROOT / f"outputs/models/cnn{suffix}.pt", weights_only=True)
    )
    model.eval()
    return model


@st.cache_resource
def load_tabular_model(model_key: str, white_balance: bool):
    """Load a saved scikit-learn pipeline (SVM or Random Forest)."""
    suffix = "_wb" if white_balance else ""
    return joblib.load(ROOT / f"outputs/models/{model_key}{suffix}.joblib")


def run_prediction(
    raw_bytes: bytes,
    model_choice: str,
    white_balance: bool,
    show_gradcam: bool = False,
):
    """Preprocess an image from raw bytes and run the selected saved model.

    Returns a dict with:
      - original: EXIF-corrected PIL image
      - model_input: 224x224 masked PIL image (or None if no banana found)
      - found: bool (False if foreground mask is empty or too small)
      - predicted: str or None
      - probs: numpy array of shape (3,) or None
      - confidence: float or None
      - note: short explanation of the probability/score scale
    """
    with Image.open(io.BytesIO(raw_bytes)) as img:
        original = ImageOps.exif_transpose(img).convert("RGB")

    # prepare() expects a file path, so write bytes to a temporary file that is
    # deleted immediately when this block exits (nothing is kept on disk).
    suffix = ".png"
    with tempfile.NamedTemporaryFile(suffix=suffix) as tmp:
        tmp.write(raw_bytes)
        tmp.flush()
        try:
            model_input, mask = prepare(tmp.name, white_balance=white_balance)
        except ValueError:
            return {
                "original": original,
                "model_input": None,
                "found": False,
                "predicted": None,
                "probs": None,
                "confidence": None,
                "note": "No foreground mask detected.",
            }

    if float(mask.mean()) < MIN_FOREGROUND_FRACTION:
        return {
            "original": original,
            "model_input": model_input,
            "found": False,
            "predicted": None,
            "probs": None,
            "confidence": None,
            "note": "Foreground mask is almost empty.",
        }

    wb_suffix = "_wb" if white_balance else ""
    gradcam_overlay = None
    gradcam_error = None

    if model_choice == "MobileNetV2 CNN":
        model = load_cnn(white_balance)
        if show_gradcam:
            with tempfile.NamedTemporaryFile(suffix=".png") as tmp_cam:
                tmp_cam.write(raw_bytes)
                tmp_cam.flush()
                try:
                    cam_result = gradcam_explain(
                        tmp_cam.name, white_balance=white_balance, model=model
                    )
                    probs = cam_result["probabilities"]
                    gradcam_overlay = cam_result["overlay"]
                except RuntimeError as error:
                    gradcam_error = str(error)
                    with torch.no_grad():
                        probs = model(NORMALIZE(model_input).unsqueeze(0)).softmax(dim=1)[0].numpy()
        else:
            with torch.no_grad():
                probs = model(NORMALIZE(model_input).unsqueeze(0)).softmax(dim=1)[0].numpy()
        best_idx = int(probs.argmax())
        note = "softmax confidence is not calibrated"
    elif model_choice == "Random Forest":
        model = load_tabular_model("forest", white_balance)
        feats = pd.DataFrame(
            [foreground_features(model_input, mask)],
            columns=[name + wb_suffix for name in NAMES],
        )
        probs = model.predict_proba(feats)[0]
        best_idx = int(model.predict(feats)[0])
        note = "tree vote fraction; softmax confidence is not calibrated"
    else:  # SVM (trained without probability=True; use decision scores via softmax)
        model = load_tabular_model("svm", white_balance)
        feats = pd.DataFrame(
            [foreground_features(model_input, mask)],
            columns=[name + wb_suffix for name in NAMES],
        )
        best_idx = int(model.predict(feats)[0])
        scores = np.asarray(model.decision_function(feats)[0], dtype=float)
        # Convert pairwise one-vs-one margins (3 pairs: 0v1, 0v2, 1v2) into
        # per-class margin totals for display only; predicted class uses model.predict().
        class_scores = np.array([
            scores[0] + scores[1],
            -scores[0] + scores[2],
            -scores[1] - scores[2],
        ])
        shifted = class_scores - class_scores.max()
        probs = np.exp(shifted) / np.exp(shifted).sum()
        note = "uncalibrated SVM score display; softmax confidence is not calibrated"

    return {
        "original": original,
        "model_input": model_input,
        "found": True,
        "predicted": LABEL_NAMES[best_idx],
        "probs": probs,
        "confidence": float(probs[best_idx]),
        "note": note,
        "gradcam_overlay": gradcam_overlay,
        "gradcam_error": gradcam_error,
    }


def save_to_own(raw_bytes: bytes, target_name: str):
    """Validate target_name and copy raw bytes to data/own/ without overwriting."""
    clean_name = target_name.strip()
    if not clean_name:
        return False, "Please enter a file name first (e.g. AK-U1_03.jpg)."
    if not OWN_PATTERN.fullmatch(clean_name):
        return (
            False,
            f"'{clean_name}' does not match the required pattern "
            "INITIALS-STAGE-NUMBER_##.jpg (e.g. AK-U1_03.jpg, where STAGE is U, S, or R).",
        )
    OWN_DIR.mkdir(parents=True, exist_ok=True)
    dest = OWN_DIR / clean_name
    if dest.exists():
        return False, f"Refused: '{dest.relative_to(ROOT)}' already exists."
    dest.write_bytes(raw_bytes)
    return True, f"Saved to {dest.relative_to(ROOT)}"


def render_image_card(
    item_key: str,
    filename: str,
    raw_bytes: bytes,
    model_choice: str,
    white_balance: bool,
    show_gradcam: bool,
):
    """Render the controls, three panels, and Save widget for one image."""
    st.subheader(filename)

    # Preview original image before prediction so the user can choose the true stage.
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            preview = ImageOps.exif_transpose(img).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as error:
        st.error(
            f"Could not read '{filename}' as an image ({error}). "
            "Please upload a valid JPG, JPEG, PNG, HEIC, or HEIF file."
        )
        st.divider()
        return
    st.image(preview, caption="Preview (choose true stage before predicting)", width=240)

    # True stage dropdown MUST be chosen before the prediction is shown.
    ctrl_col1, ctrl_col2 = st.columns([2, 1])
    with ctrl_col1:
        true_stage = st.selectbox(
            "True stage (optional)",
            options=["unknown", "unripe", "semi-ripe", "ripe"],
            index=0,
            key=f"true_{item_key}",
        )
    with ctrl_col2:
        st.write("")  # Vertical spacer to align button with selectbox.
        predict_clicked = st.button("Predict", key=f"pred_{item_key}", type="primary")

    # Store each prediction in session state so it stays visible while interacting
    # with the Save controls or other images.
    pred_store = st.session_state.setdefault("predictions", {})
    if predict_clicked:
        result = run_prediction(
            raw_bytes,
            model_choice,
            white_balance,
            show_gradcam=(show_gradcam and model_choice == "MobileNetV2 CNN"),
        )
        pred_store[item_key] = {
            "result": result,
            "model": model_choice,
            "white_balance": white_balance,
            "true_stage": true_stage,
        }
        if result["found"]:
            correct_val = (
                "N/A"
                if true_stage == "unknown"
                else ("Yes" if result["predicted"] == true_stage else "No")
            )
            st.session_state.setdefault("results", []).append({
                "filename": filename,
                "model": model_choice,
                "white_balance": "On" if white_balance else "Off",
                "predicted": result["predicted"],
                "true": true_stage,
                "confidence": f"{result['confidence']:.1%}",
                "correct?": correct_val,
            })
        else:
            st.session_state.setdefault("results", []).append({
                "filename": filename,
                "model": model_choice,
                "white_balance": "On" if white_balance else "Off",
                "predicted": "No banana found",
                "true": true_stage,
                "confidence": "—",
                "correct?": "—",
            })

    # Show three panels once Predict has been clicked for this image.
    if item_key in pred_store:
        entry = pred_store[item_key]
        res = entry["result"]
        if not res["found"]:
            st.error("No banana found")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.image(res["original"], caption="Original", use_container_width=True)
            with col2:
                if res["model_input"] is not None:
                    st.image(res["model_input"], caption="Model input (mask)", use_container_width=True)
                else:
                    st.info("No foreground mask detected.")
            with col3:
                st.warning(res["note"])
        else:
            pred_label = res["predicted"]
            conf_pct = f"{res['confidence']:.1%}"
            shown_true = entry["true_stage"]

            head_col1, head_col2 = st.columns([2, 1])
            with head_col1:
                st.markdown(f"### Prediction: **{pred_label.upper()}** ({conf_pct})")
                st.caption(res["note"])
            with head_col2:
                if shown_true == "unknown":
                    st.info(f"Model: {entry['model']}")
                elif pred_label == shown_true:
                    st.success(f"Correct (true: {shown_true})")
                else:
                    st.error(f"Incorrect (true: {shown_true})")

            col1, col2, col3 = st.columns(3)
            with col1:
                st.image(res["original"], caption="Original", use_container_width=True)
            with col2:
                st.image(
                    res["model_input"],
                    caption="Preprocessed model input (masked)",
                    use_container_width=True,
                )
            with col3:
                fig, ax = plt.subplots(figsize=(4, 3.2))
                colors = ["#4caf50", "#fbc02d", "#e65100"]
                ax.bar(LABEL_NAMES, res["probs"], color=colors)
                ax.set_ylim(0, 1)
                ax.set_ylabel("Probability / Score")
                ax.set_title("Class probabilities")
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

            if res.get("gradcam_overlay") is not None:
                st.image(
                    res["gradcam_overlay"],
                    caption="Highlights regions that influenced the score. It does not prove the model is right.",
                    width=280,
                )
            elif res.get("gradcam_error"):
                st.warning(res["gradcam_error"])

    # Optional Save button to copy this photo into data/own/ (never overwrites).
    save_col1, save_col2 = st.columns([3, 1])
    with save_col1:
        save_name = st.text_input(
            "Save to data/own/ as (e.g. AK-U1_03.jpg)",
            value="",
            placeholder="AK-U1_03.jpg",
            key=f"save_name_{item_key}",
        )
    with save_col2:
        st.write("")
        if st.button("Save to data/own/", key=f"save_btn_{item_key}"):
            ok, msg = save_to_own(raw_bytes, save_name)
            if ok:
                st.success(msg)
            else:
                st.error(msg)

    st.divider()


def main():
    st.set_page_config(page_title="Banana Ripeness Classifier", layout="wide")
    st.title("Banana Ripeness Classifier")
    st.caption(
        "Local offline demo. Uploaded or captured images are never used for training "
        "and are only saved when you click 'Save to data/own/'."
    )

    # --- Sidebar: model and white-balance selection ---
    st.sidebar.header("Model settings")
    model_choice = st.sidebar.selectbox(
        "Model",
        options=["MobileNetV2 CNN", "SVM", "Random Forest"],
        index=0,  # Default: MobileNetV2 CNN
    )
    white_balance = st.sidebar.toggle("White balance", value=False)
    st.sidebar.caption(
        "Matches the saved model variants (`*.pt` / `*.joblib` vs `*_wb`)."
    )
    is_cnn = model_choice == "MobileNetV2 CNN"
    show_gradcam = st.sidebar.toggle(
        "Show Grad-CAM",
        value=False,
        disabled=not is_cnn,
    )
    st.sidebar.caption(
        "Highlights regions that influenced the score. It does not prove the model is right."
    )

    # --- Input tabs: multi-file upload and camera ---
    tab_upload, tab_camera = st.tabs(["Upload images", "Camera"])

    with tab_upload:
        uploaded_files = st.file_uploader(
            "Choose one or more banana photos",
            type=["jpg", "jpeg", "png", "heic", "heif"],
            accept_multiple_files=True,
        )
        if uploaded_files:
            for idx, uf in enumerate(uploaded_files):
                raw_bytes = uf.getvalue()
                item_key = f"upload_{idx}_{uf.name}_{len(raw_bytes)}"
                render_image_card(item_key, uf.name, raw_bytes, model_choice, white_balance, show_gradcam)

    with tab_camera:
        camera_photo = st.camera_input("Take a photo of a banana on a light background")
        if camera_photo is not None:
            raw_bytes = camera_photo.getvalue()
            item_key = f"camera_{len(raw_bytes)}"
            render_image_card(item_key, "camera_photo.jpg", raw_bytes, model_choice, white_balance, show_gradcam)

    # --- Session results table + CSV download ---
    st.header("Session results")
    results = st.session_state.get("results", [])
    if results:
        df = pd.DataFrame(results)
        st.dataframe(df, use_container_width=True, hide_index=True)
        csv_bytes = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download CSV",
            data=csv_bytes,
            file_name="banana_session_results.csv",
            mime="text/csv",
        )
    else:
        st.info("No predictions yet in this session. Upload or capture a photo, set the optional true stage, and click Predict.")


if __name__ == "__main__":
    main()
