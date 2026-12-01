"""Local web server for the Defect Inspector.   Run:  python webapp/main.py   then open http://127.0.0.1:8000"""
import io
import os
import threading

import uvicorn
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from starlette.concurrency import run_in_threadpool

import engine

HERE = os.path.dirname(os.path.abspath(__file__))
STATIC, SAMPLES = os.path.join(HERE, "static"), os.path.join(HERE, "samples")
MAX_BYTES = 20 * 1024 * 1024

app = FastAPI(title="Defect Inspector")


@app.on_event("startup")
def _startup():
    threading.Thread(target=engine.load, daemon=True).start()   # models load in the background


@app.get("/api/health")
def health():
    return engine.status()


@app.get("/api/samples")
def samples():
    meta = {
        "neu_crazing.jpg": "Steel strip with crazing",
        "neu_inclusion.jpg": "Steel strip with inclusions",
        "neu_scratches.jpg": "Steel strip with scratches",
        "corrosion.jpg": "Corroded metal",
        "fouling.jpg": "Fouled ship hull (hard case)",
        "hull_maxres.png": "Underwater hull (hard case)",
    }
    return [{"name": n, "title": t, "url": f"/samples/{n}"} for n, t in meta.items() if os.path.exists(os.path.join(SAMPLES, n))]


@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...)):
    data = await file.read()
    if len(data) > MAX_BYTES:
        return JSONResponse(status_code=413, content={"error": "That image is larger than 20 MB."})
    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(data)))
    except Exception:
        return JSONResponse(status_code=400, content={"error": "That file isn't an image I can read (try JPG or PNG)."})
    try:
        return await run_in_threadpool(engine.analyze, img)
    except RuntimeError as e:
        return JSONResponse(status_code=503, content={"error": str(e)})
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": f"Analysis failed: {e}"})


@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC, "index.html"))


app.mount("/static", StaticFiles(directory=STATIC), name="static")
app.mount("/samples", StaticFiles(directory=SAMPLES), name="samples")

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")
