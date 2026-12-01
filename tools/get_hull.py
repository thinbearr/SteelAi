import os, sys, json, zipfile, io, collections
import requests

KEY = os.environ["RF_KEY"]            # never printed
WS, PRJ, VER = "el-esaxe", "hull-ypt0o", int(sys.argv[1]) if len(sys.argv) > 1 else 3
DEST = rf"C:\Users\mayur\Desktop\Projects\SteelAI\datasets\hull_v{VER}"

r = requests.get(f"https://api.roboflow.com/{WS}/{PRJ}/{VER}/coco-segmentation", params={"api_key": KEY}, timeout=60)
print("export request:", r.status_code)
j = r.json()
if "export" not in j:
    print({k: v for k, v in j.items() if k != "api_key"}); sys.exit(1)
link = j["export"]["link"]
print("downloading zip ...")
z = requests.get(link, timeout=600)
print("zip MB:", round(len(z.content) / 1e6, 1))
os.makedirs(DEST, exist_ok=True)
zipfile.ZipFile(io.BytesIO(z.content)).extractall(DEST)
for sp in ("train", "valid", "test"):
    f = os.path.join(DEST, sp, "_annotations.coco.json")
    if not os.path.exists(f): continue
    d = json.load(open(f)); names = {c["id"]: c["name"] for c in d["categories"]}
    cnt = collections.Counter(names[a["category_id"]] for a in d["annotations"])
    print(f"{sp}: {len(d['images'])} images, {len(d['annotations'])} annotations ->", dict(cnt))
