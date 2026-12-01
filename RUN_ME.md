# Run the training in Colab

1. https://colab.research.google.com > File > Upload notebook > `train_hull_models.ipynb`
2. Runtime > Change runtime type > **T4 GPU** > Save, then click Connect and wait for the RAM/Disk bars.
3. Left sidebar > key icon (Secrets): add `ROBOFLOW_API_KEY` = **your own** free Roboflow key, Notebook access ON.
4. Config cell (`# ---- CONFIG ----`): set `USE_PUBLIC_EXTRA = False` (hull dataset only, faster) and check
   `CLIENT_SOURCE = "roboflow"`, `RF_VERSION = 3`. `SMOKE = True` = ~5 min dry run; set it back to `False` for the real run.
5. Runtime > Run all (once). Approve the Google Drive prompt.
6. Expect ~1-1.5 h. Output files: `MyDrive/steelai_runs_v2/maskrcnn_hull_model.pth` and `best.pt` (also downloaded at the end).
7. Put both files in `idp-main/`, then `idp-main\run_webapp.bat` and open http://127.0.0.1:8000.

See `HANDOFF.md` for the full context and next steps.
