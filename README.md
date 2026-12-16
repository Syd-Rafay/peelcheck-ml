# PeelCheck — Banana Ripeness Classifier

Course project, built with AI coding tools. Three-stage banana ripeness classification (`unripe`, `semi-ripe`, `ripe`) using color baselines (SVM, Random Forest) and MobileNetV2 + Grad-CAM, with an offline-capable Streamlit web demo, FastAPI local server, and CLI prediction script.

Saved validation results (`46` images, `validation` split) are recorded in [`outputs/comparison.csv`](outputs/comparison.csv) (`0.891`–`0.978` accuracy across `svm`, `forest`, and `cnn` with/without white balance).

## Dataset

Images are excluded from this repository. The dataset licence and source URL are **not verified** (`licence not verified; download from the source`; see `data/data_dictionary.md`).

## Setup (Python 3.11 `.venv`)

```sh
cd peelcheck-ml
/Library/Frameworks/Python.framework/Versions/3.11/bin/python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Run Streamlit App (Offline After Install)

```sh
.venv/bin/streamlit run app.py --server.address localhost
```

Then open `http://localhost:8501` in your browser.

## Run FastAPI Local Server

```sh
.venv/bin/uvicorn server:app --host 0.0.0.0 --port 8000
```

## Offline CLI Prediction & Grad-CAM

```sh
.venv/bin/python predict.py <image_path> --save outputs/figures/pred_sample.png
.venv/bin/python src/gradcam.py <image_path>
```
