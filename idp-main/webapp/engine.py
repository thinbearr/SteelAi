"""Inference engine: runs the two trained models and returns clean, structured results for the web UI.

Same fusion idea as the original utils.annotate_and_classify (Mask R-CNN for all classes, YOLO-seg for Dent), but:
  * masks are thresholded at 0.5 (the original tinted every pixel with a non-zero soft mask),
  * YOLO polygons come from `masks.xyn`, which is correct for letterboxed images,
  * results are returned as data (polygons, boxes, areas) instead of a pre-drawn picture.
"""
import os
import sys
import time

import cv2
import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image

APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, APP_DIR)
os.chdir(APP_DIR)  # utils.py creates ./inference_results at import time

from utils import load_models, class_names  # noqa: E402

MASKRCNN_PATH = os.path.join(APP_DIR, "maskrcnn_hull_model.pth")
YOLO_PATH = os.path.join(APP_DIR, "best.pt")
MASKRCNN_INPUT = 384          # same input size the original app used
KEEP_ABOVE = 0.30             # server returns everything above this; the UI slider filters further
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

_models = {"mrcnn": None, "yolo": None, "error": None, "loading": False}


def load():
    """Load both models once (called in a background thread at startup)."""
    _models["loading"] = True
    try:
        for p in (MASKRCNN_PATH, YOLO_PATH):
            if not os.path.exists(p):
                raise FileNotFoundError(f"Missing model file: {os.path.basename(p)} (put it in {APP_DIR})")
        _models["mrcnn"], _models["yolo"] = load_models(MASKRCNN_PATH, YOLO_PATH)
        _models["error"] = None
    except Exception as e:  # reported by /api/health
        _models["error"] = str(e)
    finally:
        _models["loading"] = False


def status():
    return {"ready": _models["mrcnn"] is not None and _models["yolo"] is not None,
            "loading": _models["loading"], "error": _models["error"], "device": DEVICE,
            "classes": class_names[1:]}


def _polygons(mask, W, H, max_polys=6):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in sorted(cs, key=cv2.contourArea, reverse=True)[:max_polys]:
        if cv2.contourArea(c) < 12:
            continue
        a = cv2.approxPolyDP(c, 0.0025 * cv2.arcLength(c, True), True).reshape(-1, 2)
        if len(a) >= 3:
            out.append((a / np.array([W, H])).round(4).tolist())
    return out


def _record(label, score, source, polys, W, H, area_px):
    xs = [p[0] for poly in polys for p in poly]
    ys = [p[1] for poly in polys for p in poly]
    return {
        "label": label, "score": round(float(score), 3), "source": source,
        "area_pct": round(100.0 * area_px / (W * H), 2),
        "box": [round(min(xs), 4), round(min(ys), 4), round(max(xs) - min(xs), 4), round(max(ys) - min(ys), 4)],
        "polygons": polys,
    }


@torch.no_grad()
def analyze(img: Image.Image):
    if _models["mrcnn"] is None:
        raise RuntimeError(_models["error"] or "Models are still loading, try again in a moment.")
    t0 = time.time()
    img = img.convert("RGB")
    W, H = img.size
    dets = []

    # ---- YOLO-seg: used for Dent only (as in the original system) ----
    yolo_dent = False
    res = _models["yolo"].predict(img, verbose=False, conf=0.25, device=DEVICE)[0]
    if res.masks is not None:
        for i, poly in enumerate(res.masks.xyn):
            cls_id = int(res.boxes.cls[i].item())
            label = class_names[cls_id + 1] if cls_id + 1 < len(class_names) else None
            conf = float(res.boxes.conf[i].item())
            if label != "Dent" or conf < KEEP_ABOVE or len(poly) < 3:
                continue
            if conf >= 0.5:
                yolo_dent = True
            pts = np.clip(np.array(poly, dtype=np.float32), 0, 1)
            area_px = cv2.contourArea((pts * [W, H]).astype(np.float32))
            dets.append(_record(label, conf, "YOLO", [pts.round(4).tolist()], W, H, area_px))

    # ---- Mask R-CNN: all classes ----
    x = TF.to_tensor(img.resize((MASKRCNN_INPUT, MASKRCNN_INPUT), Image.LANCZOS)).unsqueeze(0).to(DEVICE)
    out = _models["mrcnn"](x)[0]
    for i in range(len(out["scores"])):
        score, lab = float(out["scores"][i]), int(out["labels"][i])
        if score < KEEP_ABOVE or lab < 1 or lab >= len(class_names):
            continue
        if lab == 1 and yolo_dent:            # original fusion rule: YOLO wins for Dent
            continue
        m = cv2.resize(out["masks"][i, 0].cpu().numpy(), (W, H)) > 0.5
        if not m.any():
            continue
        polys = _polygons(m, W, H)
        if polys:
            dets.append(_record(class_names[lab], score, "Mask R-CNN", polys, W, H, int(m.sum())))

    dets.sort(key=lambda d: -d["score"])
    for n, d in enumerate(dets, 1):
        d["id"] = n
    return {"width": W, "height": H, "detections": dets, "elapsed_ms": int((time.time() - t0) * 1000), "device": DEVICE}
