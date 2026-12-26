"""Split collected traffic-domain images into YOLO train/val (stratified positive/negative)."""
import json
import random
import shutil
from pathlib import Path

PROJ = Path(__file__).resolve().parents[1]
RAW = PROJ / "data" / "traffic_yolo" / "raw"
OUT = PROJ / "data" / "traffic_yolo" / "dataset"
rng = random.Random(20261225)
pos = sorted(p.stem for p in (RAW / "images").glob("pad_*.png"))
neg = sorted(p.stem for p in (RAW / "images").glob("neg_*.png"))
rng.shuffle(pos); rng.shuffle(neg)
n_pos_val = max(1, round(len(pos) * 0.2)); n_neg_val = max(1, round(len(neg) * 0.2))
val = pos[:n_pos_val] + neg[:n_neg_val]
train = pos[n_pos_val:] + neg[n_neg_val:]
for split in ("train", "val"):
    for sub in ("images", "labels"):
        d = OUT / sub / split
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)
for split, names in (("train", train), ("val", val)):
    for n in names:
        shutil.copy2(RAW / "images" / f"{n}.png", OUT / "images" / split / f"{n}.png")
        shutil.copy2(RAW / "labels" / f"{n}.txt", OUT / "labels" / split / f"{n}.txt")
# Note: omit `path` so Ultralytics resolves the dataset relative to this YAML's directory
# (portable across machines/checkout locations).
(OUT / "data.yaml").write_text("train: images/train\nval: images/val\nnames:\n  0: landing_pad\n")
print("train", len(train), "val", len(val), "pos_val", n_pos_val, "neg_val", n_neg_val)
