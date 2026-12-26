"""Domain-adapt the landing-pad YOLO11n detector to the multi-vehicle traffic world."""
import os
from pathlib import Path

os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("MPLBACKEND", "Agg")
from ultralytics import YOLO

PROJ = Path(__file__).resolve().parents[1]
START = PROJ / "models" / "landing_pad_yolo11n_base.pt"
if not START.exists():
    START = Path("yolo11n.pt")
DATA = PROJ / "data" / "traffic_yolo" / "dataset" / "data.yaml"
OUTNAME = "traffic_yolo11n_320"


def main():
    model = YOLO(str(START))
    model.train(
        data=str(DATA), epochs=26, imgsz=320, batch=16, device="cpu", workers=2,
        project=str(PROJ / "runs" / "yolo_domain"), name=OUTNAME, exist_ok=True,
        pretrained=True, optimizer="AdamW", lr0=0.0006, lrf=0.02, weight_decay=0.0005,
        warmup_epochs=1.5, cos_lr=True, patience=20, seed=0, deterministic=True,
        amp=False, plots=False, cache=False, val=True, save=True, save_period=-1,
        verbose=True, mosaic=1.0, close_mosaic=6, degrees=10.0, translate=0.12, scale=0.5,
        fliplr=0.5, flipud=0.5, hsv_h=0.015, hsv_s=0.4, hsv_v=0.3, erasing=0.12,
        mixup=0.0, copy_paste=0.0,
    )
    best = PROJ / "runs" / "yolo_domain" / OUTNAME / "weights" / "best.pt"
    print("TRAIN_DONE", best.exists(), str(best), flush=True)


if __name__ == "__main__":
    main()
