import os, sys, glob, shutil
import torch
from PIL import Image
import torchvision.transforms.functional as TF

ROOT = r"C:\Users\mayur\Desktop\Projects\SteelAI"
APP = os.path.join(ROOT, "idp-main")
SP = r"C:\Users\mayur\AppData\Local\Temp\claude\34e04dcdb719da31\2ecc6e1a-98fe-47ab-88af-5abf41549838\scratchpad"
OUT = os.path.join(SP, "test_out"); os.makedirs(OUT, exist_ok=True)
os.chdir(APP); sys.path.insert(0, APP)
from utils import load_models, annotate_and_classify, class_names

mrcnn, yolo = load_models("maskrcnn_hull_model.pth", "best.pt")
print("loaded OK | yolo classes:", yolo.names)

neu = os.path.join(ROOT, "datasets", "neu_det_corrected", "images", "test")
imgs = [("fouling.jpg (client sample)", os.path.join(APP, "fouling.jpg"))]
for pre in ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]:
    g = sorted(glob.glob(os.path.join(neu, pre + "_*.jpg")))
    if g: imgs.append(("NEU " + pre, g[0]))
c = sorted(glob.glob(os.path.join(ROOT, "datasets", "corrosion_bi3q3", "test", "images", "*.jpg")))
imgs += [("corrosion set A", c[0]), ("corrosion set B", c[5])]
d = sorted(glob.glob(os.path.join(SP, "smoke2", "content", "hf_cardd", "data", "*.jpg")))
imgs += [("CarDD dent A", d[0]), ("CarDD dent B", d[1])]
for p in glob.glob(os.path.join(APP, "depth_results", "*_texture.png"))[:3]:
    imgs.append(("client texture " + os.path.basename(p)[:14], p))

for name, p in imgs:
    if not os.path.exists(p): print("missing", p); continue
    ext = os.path.splitext(p)[1]
    tmp = os.path.join(OUT, f"{abs(hash(p)) % 10**8}{ext}")
    Image.open(p).convert("RGB").save(tmp.replace(ext, ".jpg")); tmp = tmp.replace(ext, ".jpg")
    res = []
    annotate_and_classify(tmp, mrcnn, yolo, "t", res, OUT)           # exactly how the app does it (resizes to 384)
    app = sorted({(class_names[r["category_id"]], round(r["score"], 2)) for r in res if r["score"] > 0.5}, key=lambda x: -x[1])[:6]
    with torch.no_grad():                                           # Mask R-CNN at native size, for comparison
        o = mrcnn([TF.to_tensor(Image.open(tmp)).to("cpu")])[0]
    nat = sorted({(class_names[int(l)], round(float(s), 2)) for l, s in zip(o["labels"], o["scores"]) if s > 0.5}, key=lambda x: -x[1])[:6]
    print(f"\n{name}\n   app path   : {app}\n   native size: {nat}")
    shutil.copy(tmp, os.path.join(OUT, "overlay_" + name.replace(' ', '_').replace('(', '').replace(')', '').replace('.', '') + ".jpg"))
