"""Our Mask R-CNN scored with the *client's own* evaluation definition (from their notebook, cell 7):
for each test image take all predicted boxes (no score filter), and count a ground-truth box as correct if some predicted box
overlaps it with IoU > 0.5. Class is ignored. Also report stricter variants for context."""
import os, json, sys
import torch, torchvision.ops as ops
import torchvision.transforms.functional as TF
from PIL import Image
sys.path.insert(0, r"C:\Users\mayur\Desktop\Projects\SteelAI\idp-main")
os.chdir(r"C:\Users\mayur\Desktop\Projects\SteelAI\idp-main")
from utils import load_models, class_names
SP = r"C:\Users\mayur\AppData\Local\Temp\claude\34e04dcdb719da31\2ecc6e1a-98fe-47ab-88af-5abf41549838\scratchpad\smoke2\content\public"
mrcnn, _ = load_models("maskrcnn_hull_model.pth", "best.pt")
CL = ["Dent", "Fouling", "corrosion", "cracks", "crazing", "inclusion", "patches", "pitted", "porosity", "rolled", "scratches"]

stats = {}
def add(group, key, n=1): stats.setdefault(group, {}).setdefault(key, 0); stats[group][key] += n

for src in ("neu", "corrosion"):
    d = os.path.join(SP, src, "test"); coco = json.load(open(os.path.join(d, "_annotations.coco.json")))
    anns = {}
    for a in coco["annotations"]: anns.setdefault(a["image_id"], []).append(a)
    for im in coco["images"]:
        g = anns.get(im["id"], [])
        if not g: continue
        gt = torch.tensor([[a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]] for a in g])
        gl = [a["category_id"] for a in g]
        with torch.no_grad():
            o = mrcnn([TF.to_tensor(Image.open(os.path.join(d, im["file_name"])).convert("RGB"))])[0]
        pb, pl, ps = o["boxes"], o["labels"], o["scores"]
        for k, a in enumerate(g):
            add(src, "gt")
            if len(pb):
                iou = ops.box_iou(pb, gt[k:k + 1])[:, 0]
                if (iou > 0.5).any(): add(src, "any_pred_iou50")                                  # their definition
                m = (iou > 0.5) & (ps > 0.5)
                if m.any(): add(src, "conf50_iou50")
                if (m & (pl == gl[k])).any(): add(src, "conf50_iou50_right_class")
    print(src, stats[src], flush=True)

tot = {}
for g in stats.values():
    for k, v in g.items(): tot[k] = tot.get(k, 0) + v
print("TOTAL", tot)
for k in ("any_pred_iou50", "conf50_iou50", "conf50_iou50_right_class"):
    print(f"{k:28s}: {100 * tot.get(k, 0) / tot['gt']:.1f}%   ({tot.get(k, 0)}/{tot['gt']})")
