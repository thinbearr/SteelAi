# Instructions for Claude

**Read `HANDOFF.md` first.** It explains the project, everything already done, the measured results, and the ordered list of what is left.

Quick orientation:
- Goal: retrain a hull/steel defect detector (Mask R-CNN + YOLO-seg, 11 classes) and give it a clear UI. The client's repo (`idp-main/`) is the app; we rebuilt the models.
- Next critical step: run `train_hull_models.ipynb` on a GPU (Colab/Kaggle) on the **public hull dataset** `el-esaxe/hull-ypt0o` v3, then compare with `tools/compare_hull.py` (target: box AP50 > 0.60, > 64% boxes found).
- The laptop has no NVIDIA GPU: never train locally.

Rules:
- Never commit or print secrets/API keys. Never use the Roboflow key found in the client's notebook. The user supplies their own key (Colab Secrets / `RF_KEY` env var).
- This repo is **public**. The client's private app files are git-ignored on purpose (list in `.gitignore`): never add them unless the user makes the repo private. Don't commit weights (`*.pt`, `*.pth`), `datasets/`, or `.venv`.
- Be honest about what is measured vs assumed. Use short, plain-language explanations; give numbered steps when the user must act in Colab.
- Confirm with the user before pushing, publishing, or contacting anyone.
