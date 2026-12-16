"""Export saved SVM and Random Forest pipelines to JSON for offline iOS inference."""
import json
import sys
from pathlib import Path

import joblib
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from baselines import NAMES
from preprocess import ROOT, prepare


def export_pipeline_bundle(wb: bool) -> dict:
    suffix = "_wb" if wb else ""
    svm_pipe = joblib.load(ROOT / f"outputs/models/svm{suffix}.joblib")
    rf_pipe = joblib.load(ROOT / f"outputs/models/forest{suffix}.joblib")

    svm_scaler = svm_pipe.named_steps["standardscaler"]
    svc = svm_pipe.named_steps["svc"]

    rf_scaler = rf_pipe.named_steps["standardscaler"]
    rf = rf_pipe.named_steps["randomforestclassifier"]

    trees = []
    for est in rf.estimators_:
        t = est.tree_
        # Normalize leaf value counts to class probabilities [p0, p1, p2].
        probs = []
        for node_vals in t.value[:, 0, :]:
            total = float(node_vals.sum())
            probs.append((node_vals / total).tolist() if total > 0 else [0.0, 0.0, 0.0])
        trees.append({
            "children_left": t.children_left.tolist(),
            "children_right": t.children_right.tolist(),
            "feature": t.feature.tolist(),
            "threshold": [float(x) for x in t.threshold.tolist()],
            "probs": probs,
        })

    return {
        "svm": {
            "scaler_mean": svm_scaler.mean_.tolist(),
            "scaler_scale": svm_scaler.scale_.tolist(),
            "gamma": float(svc._gamma),
            "support_vectors": svc.support_vectors_.tolist(),
            "dual_coef": svc.dual_coef_.tolist(),
            "intercept": svc.intercept_.tolist(),
            "n_support": svc.n_support_.tolist(),
        },
        "forest": {
            "scaler_mean": rf_scaler.mean_.tolist(),
            "scaler_scale": rf_scaler.scale_.tolist(),
            "trees": trees,
        },
    }


def main():
    bundle = {
        "feature_names": NAMES,
        "off": export_pipeline_bundle(False),
        "wb": export_pipeline_bundle(True),
    }
    out_path = ROOT / "ios/PeelCheck/PeelCheck/PeelCheckBaselines.json"
    out_path.write_text(json.dumps(bundle))
    size_kb = out_path.stat().st_size / 1024.0
    print(f"Exported {out_path.relative_to(ROOT)} ({size_kb:.1f} KB)")

    # Quick self-check on Green_100.jpg
    sample = ROOT / "data/public_subset/unripe/Green_100.jpg"
    for wb_flag, key in [(False, "off"), (True, "wb")]:
        suffix = "_wb" if wb_flag else ""
        img, mask = prepare(sample, white_balance=wb_flag)
        pixels = np.column_stack((np.asarray(img)[mask], np.asarray(img.convert("HSV"))[mask]))
        feats = np.r_[pixels.mean(axis=0), pixels.std(axis=0), (pixels[:, 5] < 80).mean()].reshape(1, -1)

        svm_pipe = joblib.load(ROOT / f"outputs/models/svm{suffix}.joblib")
        rf_pipe = joblib.load(ROOT / f"outputs/models/forest{suffix}.joblib")
        print(
            f"  WB={wb_flag}: SVM pred={int(svm_pipe.predict(feats)[0])} "
            f"decision={np.round(svm_pipe.decision_function(feats)[0], 4).tolist()} "
            f"| Forest probs={np.round(rf_pipe.predict_proba(feats)[0], 4).tolist()}"
        )


if __name__ == "__main__":
    main()
