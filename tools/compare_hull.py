"""Same 90 hull test photos, two models: ours (retrained on public steel data, v1) vs the client team's hosted Roboflow model hull-ypt0o/1."""
import os, sys, json, base64, io, contextlib, collections
import numpy as np, torch, requests
import torchvision.transforms.functional as TF
import torchvision.ops as ops
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

APP = r"C:\Users\mayur\Desktop\Projects\SteelAI\idp-main"
sys.path.insert(0, APP); os.chdir(APP)
from utils import load_models, class_names
KEY = os.environ["RF_KEY"]
D = r"C:\Users\mayur\Desktop\Projects\SteelAI\datasets\hull_v3\test"
CL = [c.lower() for c in class_names[1:]]                      # our label ids 1..11
NAME = {c.lower(): i + 1 for i, c in enumerate(class_names[1:])}

coco = json.load(open(os.path.join(D, "_annotations.coco.json")))
cat2id = {c["id"]: NAME[c["name"].lower()] for c in coco["categories"] if c["name"].lower() in NAME}
gt = {"images": [{"id": im["id"], "width": im["width"], "height": im["height"]} for im in coco["images"]],
      "annotations": [], "categories": [{"id": i + 1, "name": n} for i, n in enumerate(CL)]}
for a in coco["annotations"]:
    if a["category_id"] in cat2id:
        gt["annotations"].append({"id": a["id"], "image_id": a["image_id"], "category_id": cat2id[a["category_id"]],
                                  "bbox": a["bbox"], "area": a["bbox"][2] * a["bbox"][3], "iscrowd": 0})
G = COCO(); G.dataset = gt
with contextlib.redirect_stdout(io.StringIO()): G.createIndex()

mrcnn, _ = load_models("maskrcnn_hull_model.pth", "best.pt")
ours, theirs = [], []
for n, im in enumerate(coco["images"]):
    p = os.path.join(D, im["file_name"]); img = Image.open(p).convert("RGB")
    with torch.no_grad():
        o = mrcnn([TF.to_tensor(img)])[0]
    for b, l, s in zip(o["boxes"], o["labels"], o["scores"]):
        x1, y1, x2, y2 = b.tolist(); ours.append({"image_id": im["id"], "category_id": int(l), "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(s)})
    buf = io.BytesIO(); img.save(buf, "JPEG", quality=92)
    r = requests.post("https://serverless.roboflow.com/hull-ypt0o/1", params={"api_key": KEY, "confidence": 5, "overlap": 50},
                      data=base64.b64encode(buf.getvalue()), headers={"Content-Type": "application/x-www-form-urlencoded"}, timeout=90)
    if r.status_code != 200:
        print("hosted model error", r.status_code, r.text[:200]); sys.exit(1)
    for pr in r.json().get("predictions", []):
        c = NAME.get(pr["class"].lower())
        if c: theirs.append({"image_id": im["id"], "category_id": c, "score": float(pr["confidence"]),
                             "bbox": [pr["x"] - pr["width"] / 2, pr["y"] - pr["height"] / 2, pr["width"], pr["height"]]})
    if (n + 1) % 15 == 0: print("done", n + 1, "/", len(coco["images"]), flush=True)

def report(name, dets):
    print(f"\n===== {name}  ({len(dets)} raw detections)")
    if not dets: print("  no detections"); return
    with contextlib.redirect_stdout(io.StringIO()):
        E = COCOeval(G, G.loadRes(dets), "bbox"); E.evaluate(); E.accumulate(); E.summarize()
    print(f"  box AP@[.5:.95] = {E.stats[0]:.3f}   AP50 = {E.stats[1]:.3f}")
    row = []
    for k, n in enumerate(CL):
        p = E.eval["precision"][0, :, k, 0, 2]; p = p[p > -1]            # AP at IoU 0.5
        row.append(f"{n}={p.mean():.2f}" if p.size else f"{n}=n/a")
    print("  per-class AP50:", "  ".join(row))
    # "client metric": GT box found by any prediction with IoU>0.5
    byimg = collections.defaultdict(list)
    for d in dets: byimg[d["image_id"]].append(d)
    hit = tot = 0
    for a in gt["annotations"]:
        tot += 1
        pb = [d["bbox"] for d in byimg.get(a["image_id"], [])]
        if not pb: continue
        P = torch.tensor([[x, y, x + w, y + h] for x, y, w, h in pb]); g = a["bbox"]
        if (ops.box_iou(P, torch.tensor([[g[0], g[1], g[0] + g[2], g[1] + g[3]]]))[:, 0] > 0.5).any(): hit += 1
    print(f"  GT boxes found at IoU>0.5 (class ignored): {100 * hit / tot:.1f}%  ({hit}/{tot})")

print("\nTest set:", len(gt["images"]), "images,", len(gt["annotations"]), "boxes")
report("OURS (v1: public steel data only)", ours)
report("CLIENT'S hosted model hull-ypt0o/1", theirs)
