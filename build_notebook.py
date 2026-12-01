"""Builds train_hull_models.ipynb (run once locally: python build_notebook.py)."""
import json, os

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n").splitlines(True)})


md(r'''
# SteelAI: retrain the hull / steel defect models (Mask R-CNN + YOLO-seg)

Runtime > Change runtime type > **T4 GPU**, then **Run all**.

Outputs (saved to Google Drive `MyDrive/steelai_runs` and offered as a download):
- `maskrcnn_hull_model.pth` (state_dict, 12 outputs incl. background: drops into `idp-main/utils.py`)
- `best.pt` (YOLO segmentation, class 0 = Dent: drops into `idp-main/utils.py`)

Default mode downloads the **public hull dataset** (universe.roboflow.com/el-esaxe/hull-ypt0o, CC BY 4.0, 11 classes incl. Fouling and Dent) and uses its
valid/test splits for evaluation, then adds extra public data (corrosion boxes, CarDD dents, Roboflow dent/porosity sets) to training only. **Before you run:** left sidebar > key icon (Secrets) > add `ROBOFLOW_API_KEY` (your own free key) and
switch "Notebook access" on. Without a key the hull dataset cannot be downloaded (set `CLIENT_SOURCE = "zip"` and upload a COCO-segmentation export from that Universe page,
or `"none"` for other public data only). For a faster run set `USE_PUBLIC_EXTRA = False` (hull dataset only).
''')

code(r'''
!pip -q install roboflow ultralytics pycocotools huggingface_hub
import os, json, glob, random, shutil, math, time, contextlib, io, xml.etree.ElementTree as ET
import numpy as np, torch
from PIL import Image
print("CUDA:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "(no GPU: enable T4)")
from google.colab import drive
drive.mount("/content/drive")
''')

code(r'''
# ---------------- CONFIG ----------------
CLASSES = ["Dent", "Fouling", "corrosion", "cracks", "crazing", "inclusion",
           "patches", "pitted", "porosity", "rolled", "scratches"]      # same order as idp-main/utils.py (0 = background)
NAME2ID = {n: i + 1 for i, n in enumerate(CLASSES)}
NUM_CLASSES = len(CLASSES) + 1
LOW2NAME = {n.lower(): n for n in CLASSES}
ALIASES = {"pitted_surface": "pitted", "rolled-in_scale": "rolled", "rolled_in_scale": "rolled", "crack": "cracks",
           "scratch": "scratches", "rust": "corrosion", "rust-spot": "corrosion", "rust spot": "corrosion"}
def canon(n):
    k = n.strip().lower(); k = ALIASES.get(k, k)
    return LOW2NAME.get(k)                          # anything else (Bio_Fouling-ZnRo, Slippage, smudge, ...) is dropped

OUT = "/content/drive/MyDrive/steelai_runs_v2"   # new folder so the first model in steelai_runs is not overwritten
os.makedirs(OUT, exist_ok=True)
try:                                           # optional: avoids Hugging Face rate limits (429) on the CarDD download
    from google.colab import userdata
    os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
except Exception:
    pass

CLIENT_SOURCE = "roboflow"     # "roboflow" = download the PUBLIC hull dataset (CC BY 4.0) with YOUR key | "zip" | "none" = other public data only
RF_WORKSPACE, RF_PROJECT, RF_VERSION = "el-esaxe", "hull-ypt0o", 3   # public Roboflow Universe dataset: universe.roboflow.com/el-esaxe/hull-ypt0o
USE_PUBLIC_EXTRA = True        # public corrosion/crack boxes (+ NEU-DET when there is no client data)
USE_CARDD_DENT = True          # up to MAX_CARDD dent images from CarDD (car panels: different domain, but the only open dent masks)
MAX_CARDD = 800
# Public Roboflow Universe sets (need YOUR own free Roboflow key in the Colab secret ROBOFLOW_API_KEY). Each is skipped if it fails.
RF_PUBLIC = [("learning-kunzh", "dent_polygon"), ("dank1ng", "segmentation-l6zbf"),
             ("abishekk", "weld-inspect-segmentation-xkafb"), ("faza", "welding-defects-jagfn")]
MY_EXTRA_COCO = []             # optional: folders on Drive that contain train/valid/test/_annotations.coco.json (e.g. LIACI fouling you export yourself)
EPOCHS_MRCNN, EPOCHS_YOLO, BATCH = 20, 50, 4
BALANCE_RARE_CLASSES = True
SMOKE = False                  # True = tiny run to check the pipeline
''')

md("## 1. Client data (the main dataset)")
code(r'''
CLIENT_ROOT = None
def find_root(base):
    hits = glob.glob(os.path.join(base, "**", "train", "_annotations.coco.json"), recursive=True)
    return os.path.dirname(os.path.dirname(hits[0])) if hits else None

if CLIENT_SOURCE == "roboflow":
    try:
        from google.colab import userdata
        from roboflow import Roboflow
        rf = Roboflow(api_key=userdata.get("ROBOFLOW_API_KEY"))     # YOUR own free key (Colab secret)
        ds = rf.workspace(RF_WORKSPACE).project(RF_PROJECT).version(RF_VERSION).download("coco-segmentation", location="/content/client")
        CLIENT_ROOT = find_root("/content/client")
    except Exception as e:
        print("!! Could not download the hull dataset:", repr(e)[:200])
        print("!! Add your Roboflow key as the Colab secret ROBOFLOW_API_KEY (Notebook access ON) and rerun this cell,")
        print("!! or set CLIENT_SOURCE = 'none' to train on other public data only.")
elif CLIENT_SOURCE == "zip":
    from google.colab import files
    up = files.upload(); z = next(iter(up))
    shutil.unpack_archive(z, "/content/client")
    CLIENT_ROOT = find_root("/content/client")
print("client data root:", CLIENT_ROOT)
if CLIENT_ROOT:
    for sp in ("train", "valid", "test"):
        f = os.path.join(CLIENT_ROOT, sp, "_annotations.coco.json")
        if os.path.exists(f):
            d = json.load(open(f)); print(sp, len(d["images"]), "images", len(d["annotations"]), "annotations")
''')

md("## 2. Public extra data (downloaded automatically, converted to COCO)\n"
   "NEU-DET and the corrosion set have **boxes only**, so their masks are filled rectangles (approximate). "
   "They are added to the **train split only**, so validation/test numbers stay clean. NEU-DET is skipped when the client data is present "
   "(the client's set already contains NEU images). NEU-DET has no stated upstream licence: check before commercial use.")
code(r'''
from huggingface_hub import snapshot_download
PUB = "/content/public"
def new_coco():
    return {"images": [], "annotations": [], "categories": [{"id": i + 1, "name": n} for i, n in enumerate(CLASSES)]}

class Emitter:
    def __init__(self, tag):
        self.tag = tag; self.coco = {}; self.n = 0
    def add(self, split, src, boxes):
        """boxes: list of (class_name, x1, y1, x2, y2[, polygons]) in pixels. Returns True if image kept."""
        keep = [(canon(c), *b) for c, *b in boxes if canon(c)]
        if not keep: return False
        d = os.path.join(PUB, self.tag, split); os.makedirs(d, exist_ok=True)
        c = self.coco.setdefault(split, new_coco())
        w, h = Image.open(src).size
        name = f"{self.n:05d}_" + os.path.basename(src); self.n += 1
        shutil.copy(src, os.path.join(d, name))
        iid = len(c["images"]) + 1
        c["images"].append({"id": iid, "file_name": name, "width": w, "height": h})
        for cn, x1, y1, x2, y2, *rest in keep:
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
            if x2 - x1 < 2 or y2 - y1 < 2: continue
            seg = rest[0] if rest and rest[0] else [[x1, y1, x2, y1, x2, y2, x1, y2]]   # real polygons if given, else filled box
            c["annotations"].append({"id": len(c["annotations"]) + 1, "image_id": iid, "category_id": NAME2ID[cn],
                "bbox": [x1, y1, x2 - x1, y2 - y1], "area": (x2 - x1) * (y2 - y1), "iscrowd": 0, "segmentation": seg})
        return True
    def save(self):
        for sp, c in self.coco.items():
            json.dump(c, open(os.path.join(PUB, self.tag, sp, "_annotations.coco.json"), "w"))
            print(self.tag, sp, len(c["images"]), "images", len(c["annotations"]), "boxes")

PUB_ROOTS = {}
if USE_PUBLIC_EXTRA:
    # ---- corrosion-bi3q3 (CC BY 4.0, YOLO boxes: Slippage / corrosion / crack) ----
    p = snapshot_download("LibreYOLO/corrosion-bi3q3", repo_type="dataset", local_dir="/content/hf_corrosion")
    names = [l.strip()[2:] for l in open(os.path.join(p, "data.yaml")) if l.startswith("- ")]
    em = Emitter("corrosion")
    for sp_src, sp in (("train", "train"), ("valid", "valid"), ("test", "test")):
        for lab in glob.glob(os.path.join(p, sp_src, "labels", "*.txt")):
            img = glob.glob(os.path.join(p, sp_src, "images", os.path.basename(lab)[:-4] + ".*"))
            if not img: continue
            w, h = Image.open(img[0]).size; boxes = []
            for line in open(lab):
                v = line.split()
                if len(v) < 5: continue
                ci, cx, cy, bw, bh = int(v[0]), *map(float, v[1:5])
                boxes.append((names[ci], (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
            em.add(sp, img[0], boxes)
    em.save(); PUB_ROOTS["corrosion"] = os.path.join(PUB, "corrosion")

    # ---- NEU-DET (corrected, VOC boxes), only when there is no client data ----
    if CLIENT_ROOT is None:
        p = snapshot_download("KeenForgeAI/NEU-DET-corrected", repo_type="dataset", local_dir="/content/hf_neu",
                               allow_patterns=["images/*", "annotations/*", "ImageSets/*"], max_workers=4)   # skips the YOLO-label copy: 1/3 fewer requests
        imgs = {}
        for dp, _, fs in os.walk(p):
            for f in fs:
                if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")): imgs[os.path.splitext(f)[0]] = os.path.join(dp, f)
        em = Emitter("neu")
        for sp_src, sp in (("train", "train"), ("val", "valid"), ("test", "test")):
            for line in open(os.path.join(p, "ImageSets", sp_src + ".txt")):
                stem = os.path.splitext(line.strip())[0]
                xmlf = os.path.join(p, "annotations", stem + ".xml")
                if stem not in imgs or not os.path.exists(xmlf): continue
                boxes = []
                for o in ET.parse(xmlf).getroot().iter("object"):
                    b = o.find("bndbox")
                    boxes.append((o.find("name").text.strip(), *[float(b.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax")]))
                em.add(sp, imgs[stem], boxes)
        em.save(); PUB_ROOTS["neu"] = os.path.join(PUB, "neu")

    # ---- Dent from CarDD (FiftyOne samples.json; boxes + per-instance masks) ----
    if USE_CARDD_DENT:
        try:
            import cv2
            from huggingface_hub import hf_hub_download
            sj = hf_hub_download("mouen5/CarDD", "samples.json", repo_type="dataset", local_dir="/content/hf_cardd")
            smp = [s for s in json.load(open(sj))["samples"] if any(d["label"] == "dent" for d in s["segmentations"]["detections"])]
            random.Random(0).shuffle(smp); smp = smp[:MAX_CARDD]
            snapshot_download("mouen5/CarDD", repo_type="dataset", local_dir="/content/hf_cardd", allow_patterns=[s["filepath"] for s in smp])
            import zlib, base64
            em = Emitter("cardd"); rng = random.Random(1)
            for s in smp:
                src = os.path.join("/content/hf_cardd", s["filepath"])
                if not os.path.exists(src): continue
                W, H = Image.open(src).size; boxes = []
                for d in s["segmentations"]["detections"]:
                    if d["label"] != "dent": continue
                    bx, by, bw, bh = d["bounding_box"]; x1, y1, x2, y2 = bx * W, by * H, (bx + bw) * W, (by + bh) * H
                    polys = None
                    try:
                        m = np.load(io.BytesIO(zlib.decompress(base64.b64decode(d["mask"]["$binary"]["base64"]))), allow_pickle=False).astype(np.uint8)
                        full = np.zeros((H, W), np.uint8); X1, Y1 = int(round(x1)), int(round(y1))
                        mh, mw = m.shape; full[Y1:Y1 + mh, X1:X1 + mw] = m[:H - Y1, :W - X1]
                        cs, _ = cv2.findContours(full, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        polys = [c.flatten().tolist() for c in cs if len(c) >= 3] or None
                    except Exception:
                        polys = None
                    boxes.append(("dent", x1, y1, x2, y2, polys))
                r = rng.random(); em.add("train" if r < 0.8 else ("valid" if r < 0.9 else "test"), src, boxes)
            em.save(); PUB_ROOTS["cardd"] = os.path.join(PUB, "cardd")
        except Exception as e:
            print("CarDD skipped:", repr(e))

    # ---- public Roboflow Universe sets (your own key) ----
    try:
        from google.colab import userdata
        from roboflow import Roboflow
        rf2 = Roboflow(api_key=userdata.get("ROBOFLOW_API_KEY"))
        for ws, pj in RF_PUBLIC:
            try:
                proj = rf2.workspace(ws).project(pj)
                try: ver = max(int(str(v.version).split("/")[-1]) for v in proj.versions())
                except Exception: ver = 1
                loc = proj.version(ver).download("coco-segmentation", location=f"/content/rf_{pj}").location
                names = set()
                for sp in ("train", "valid", "test"):
                    f = os.path.join(loc, sp, "_annotations.coco.json")
                    if os.path.exists(f): names |= {c["name"] for c in json.load(open(f))["categories"]}
                print(f"{pj} v{ver}: classes {sorted(names)} -> kept {sorted({canon(n) for n in names if canon(n)})}")
                if any(canon(n) for n in names): PUB_ROOTS["rf_" + pj] = loc
            except Exception as e:
                print("Roboflow set skipped:", ws, pj, repr(e)[:150])
    except Exception as e:
        print("Roboflow public sets skipped (add your ROBOFLOW_API_KEY secret):", repr(e)[:120])

for r in MY_EXTRA_COCO: PUB_ROOTS["mine_" + os.path.basename(r.rstrip("/"))] = r

TRAIN_SRC, VAL_SRC, TEST_SRC = [], [], []
if CLIENT_ROOT:   # client data defines val/test; all extra data only goes to train
    TRAIN_SRC += [(CLIENT_ROOT, "train")]; VAL_SRC += [(CLIENT_ROOT, "valid")]; TEST_SRC += [(CLIENT_ROOT, "test")]
    for r in PUB_ROOTS.values(): TRAIN_SRC += [(r, s) for s in ("train", "valid", "test")]
else:             # public only: every source keeps its own train/valid/test split
    for r in PUB_ROOTS.values():
        TRAIN_SRC += [(r, "train")]; VAL_SRC += [(r, "valid")]; TEST_SRC += [(r, "test")]
print("train sources:", len(TRAIN_SRC), "| val:", len(VAL_SRC), "| test:", len(TEST_SRC))
assert TRAIN_SRC, "No training data. Check CLIENT_SOURCE / USE_PUBLIC_EXTRA."
''')

md("## 3. Dataset, model, evaluation (class ids are remapped by **name**, which fixes the id-shift problem in the original notebook)")
code(r'''
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from pycocotools import mask as mask_utils
import torchvision.transforms.functional as TF
from torchvision.models.detection import maskrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

class HullDS(Dataset):
    def __init__(self, sources, train=False):
        self.train = train; self.items = []
        for root, sp in sources:
            d = os.path.join(root, sp); f = os.path.join(d, "_annotations.coco.json")
            if not os.path.exists(f): continue
            with contextlib.redirect_stdout(io.StringIO()): coco = COCO(f)
            cmap = {c["id"]: NAME2ID[canon(c["name"])] for c in coco.loadCats(coco.getCatIds()) if canon(c["name"])}
            for iid in coco.getImgIds():
                anns = [a for a in coco.loadAnns(coco.getAnnIds(imgIds=iid)) if a["category_id"] in cmap
                        and a["bbox"][2] > 1 and a["bbox"][3] > 1 and not a.get("iscrowd", 0)]
                if anns: self.items.append((coco, d, cmap, coco.imgs[iid], anns))
    def __len__(self): return len(self.items)
    def load(self, i):
        coco, d, cmap, info, anns = self.items[i]
        img = Image.open(os.path.join(d, info["file_name"])).convert("RGB")
        boxes, labels, masks = [], [], []
        for a in anns:
            x, y, w, h = a["bbox"]; boxes.append([x, y, x + w, y + h]); labels.append(cmap[a["category_id"]])
            try:
                m = coco.annToMask(a) if a.get("segmentation") else None
            except Exception:
                m = None
            if m is None:
                m = np.zeros((info["height"], info["width"]), np.uint8); m[int(y):int(y + h) + 1, int(x):int(x + w) + 1] = 1
            masks.append(m)
        return img, np.array(boxes, np.float32), np.array(labels, np.int64), np.stack(masks).astype(np.uint8)
    def __getitem__(self, i):
        img, boxes, labels, masks = self.load(i)
        img = TF.to_tensor(img); boxes = torch.tensor(boxes); masks = torch.tensor(masks)
        if self.train:
            W = img.shape[-1]; H = img.shape[-2]
            if random.random() < 0.5:
                img = img.flip(-1); masks = masks.flip(-1); boxes = torch.stack([W - boxes[:, 2], boxes[:, 1], W - boxes[:, 0], boxes[:, 3]], 1)
            if random.random() < 0.3:
                img = img.flip(-2); masks = masks.flip(-2); boxes = torch.stack([boxes[:, 0], H - boxes[:, 3], boxes[:, 2], H - boxes[:, 1]], 1)
            img = TF.adjust_brightness(img, random.uniform(0.8, 1.2)); img = TF.adjust_contrast(img, random.uniform(0.8, 1.2)).clamp(0, 1)
        return img, {"boxes": boxes, "labels": torch.tensor(labels), "masks": masks, "image_id": torch.tensor([i])}

def collate(b): return tuple(zip(*b))

train_ds, val_ds, test_ds = HullDS(TRAIN_SRC, True), HullDS(VAL_SRC), HullDS(TEST_SRC)
print("images  train/val/test:", len(train_ds), len(val_ds), len(test_ds))
counts = np.zeros(NUM_CLASSES)
for it in train_ds.items:
    for a in it[4]: counts[it[2][a["category_id"]]] += 1
print({CLASSES[i - 1]: int(counts[i]) for i in range(1, NUM_CLASSES)})
if SMOKE:
    train_ds.items, val_ds.items, test_ds.items = train_ds.items[:8], val_ds.items[:4], test_ds.items[:4]

if BALANCE_RARE_CLASSES:
    w = [max(1 / math.sqrt(max(counts[it[2][a["category_id"]]], 1)) for a in it[4]) for it in train_ds.items]
    sampler = WeightedRandomSampler(w, num_samples=len(w), replacement=True)
    train_loader = DataLoader(train_ds, batch_size=BATCH, sampler=sampler, collate_fn=collate, num_workers=2)
else:
    train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True, collate_fn=collate, num_workers=2)

def get_model():
    m = maskrcnn_resnet50_fpn(weights="DEFAULT")
    m.roi_heads.box_predictor = FastRCNNPredictor(m.roi_heads.box_predictor.cls_score.in_features, NUM_CLASSES)
    m.roi_heads.mask_predictor = MaskRCNNPredictor(m.roi_heads.mask_predictor.conv5_mask.in_channels, 256, NUM_CLASSES)
    return m

def build_gt(ds):
    g = {"images": [], "annotations": [], "categories": [{"id": i + 1, "name": n} for i, n in enumerate(CLASSES)]}
    for i in range(len(ds)):
        img, boxes, labels, masks = ds.load(i)
        g["images"].append({"id": i, "width": img.width, "height": img.height})
        for b, l, m in zip(boxes, labels, masks):
            rle = mask_utils.encode(np.asfortranarray(m)); rle["counts"] = rle["counts"].decode()
            g["annotations"].append({"id": len(g["annotations"]) + 1, "image_id": i, "category_id": int(l), "iscrowd": 0,
                "bbox": [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])], "area": float(m.sum()), "segmentation": rle})
    gt = COCO(); gt.dataset = g
    with contextlib.redirect_stdout(io.StringIO()): gt.createIndex()
    return gt

@torch.no_grad()
def evaluate(model, ds, device, verbose=False):
    if len(ds) == 0: return 0.0
    model.eval(); gt = build_gt(ds); dets = []
    for imgs, tgts in DataLoader(ds, batch_size=2, collate_fn=collate):
        outs = model([i.to(device) for i in imgs])
        for o, t in zip(outs, tgts):
            for b, l, s, m in zip(o["boxes"].cpu(), o["labels"].cpu(), o["scores"].cpu(), o["masks"].cpu()):
                if s < 0.05: continue
                rle = mask_utils.encode(np.asfortranarray((m[0].numpy() > 0.5).astype(np.uint8))); rle["counts"] = rle["counts"].decode()
                x1, y1, x2, y2 = b.tolist()
                dets.append({"image_id": int(t["image_id"]), "category_id": int(l), "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(s), "segmentation": rle})
    if not dets: print("no detections"); return 0.0
    res = {}
    for typ in ("bbox", "segm"):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            E = COCOeval(gt, gt.loadRes(dets), typ); E.evaluate(); E.accumulate(); E.summarize()
        res[typ] = E.stats[0]
        if verbose:
            print(f"\n== {typ}: AP@[.5:.95]={E.stats[0]:.3f}  AP50={E.stats[1]:.3f}  AR100={E.stats[8]:.3f}")
            for k, n in enumerate(CLASSES):
                p = E.eval["precision"][:, :, k, 0, 2]; p = p[p > -1]
                print(f"   {n:11s} AP={p.mean() if p.size else float('nan'):.3f}")
    print(f"   val  box AP {res['bbox']:.3f} | mask AP {res['segm']:.3f}")
    return res["segm"]
''')

md("## 4. Train Mask R-CNN (ResNet50-FPN, COCO-pretrained)")
code(r'''
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = get_model().to(device)
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.SGD(params, lr=0.005, momentum=0.9, weight_decay=0.0005)
epochs = 1 if SMOKE else EPOCHS_MRCNN
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
best, best_path = -1, os.path.join(OUT, "maskrcnn_hull_model.pth")
warm = torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.05, total_iters=min(200, max(1, len(train_loader))))
t0 = time.time()
for ep in range(epochs):
    model.train(); tot = 0
    for it, (imgs, tgts) in enumerate(train_loader):
        imgs = [i.to(device) for i in imgs]; tgts = [{k: v.to(device) for k, v in t.items()} for t in tgts]
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            loss = sum(model(imgs, tgts).values())
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        if ep == 0: warm.step()
        tot += loss.item()
    sched.step()
    print(f"epoch {ep + 1}/{epochs}  loss {tot / max(1, len(train_loader)):.4f}  ({(time.time() - t0) / 60:.1f} min)")
    score = evaluate(model, val_ds, device) if len(val_ds) else -ep
    if score > best:
        best = score; torch.save(model.state_dict(), best_path); print("   saved best ->", best_path)
print("best val mask AP:", best)
''')

md("## 5. Final test report (per class)")
code(r'''
model = get_model(); model.load_state_dict(torch.load(best_path, map_location=device)); model.to(device)
evaluate(model, test_ds if len(test_ds) else val_ds, device, verbose=True)
''')

md("## 6. Train YOLO segmentation (best.pt, class 0 = Dent as `idp-main/utils.py` expects)")
code(r'''
from ultralytics import YOLO
YD = "/content/yolo_data"; shutil.rmtree(YD, ignore_errors=True)
def to_yolo(ds, split):
    os.makedirs(f"{YD}/{split}/images", exist_ok=True); os.makedirs(f"{YD}/{split}/labels", exist_ok=True)
    for i, (coco, d, cmap, info, anns) in enumerate(ds.items):
        stem = f"{split}_{i:05d}"; W, H = info["width"], info["height"]
        shutil.copy(os.path.join(d, info["file_name"]), f"{YD}/{split}/images/{stem}.jpg")
        lines = []
        for a in anns:
            polys = a.get("segmentation") if isinstance(a.get("segmentation"), list) else None
            if not polys:
                x, y, w, h = a["bbox"]; polys = [[x, y, x + w, y, x + w, y + h, x, y + h]]
            for p in polys:
                if len(p) < 6: continue
                xy = np.array(p, float).reshape(-1, 2) / [W, H]
                lines.append(f"{cmap[a['category_id']] - 1} " + " ".join(f"{v:.5f}" for v in xy.clip(0, 1).flatten()))
        open(f"{YD}/{split}/labels/{stem}.txt", "w").write("\n".join(lines))
to_yolo(train_ds, "train"); to_yolo(val_ds if len(val_ds) else test_ds, "val")
open(f"{YD}/data.yaml", "w").write(f"path: {YD}\ntrain: train/images\nval: val/images\nnames:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES)))
y = YOLO("yolov8s-seg.pt")
y.train(data=f"{YD}/data.yaml", epochs=1 if SMOKE else EPOCHS_YOLO, imgsz=640, batch=16, project=OUT + "/yolo", name="run", exist_ok=True, patience=15, plots=False)
shutil.copy(os.path.join(OUT, "yolo", "run", "weights", "best.pt"), os.path.join(OUT, "best.pt"))
print("saved", os.path.join(OUT, "best.pt"))
''')

md("## 7. Download the two files and put them in `idp-main/`")
code(r'''
from google.colab import files
for f in ("maskrcnn_hull_model.pth", "best.pt"):
    print(f, round(os.path.getsize(os.path.join(OUT, f)) / 1e6, 1), "MB"); files.download(os.path.join(OUT, f))
''')

nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                   "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "cells": cells}
path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "train_hull_models.ipynb")
json.dump(nb, open(path, "w", encoding="utf-8"), indent=1)
print("wrote", path)
