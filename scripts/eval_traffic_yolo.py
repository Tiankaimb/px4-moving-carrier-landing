"""Evaluate domain-adapted YOLO: val metrics + false positives on old-attempt frames."""
import os, sys, json
from pathlib import Path
os.environ.setdefault("YOLO_OFFLINE", "true")
from ultralytics import YOLO
import cv2
import numpy as np
PROJ=Path(__file__).resolve().parents[1]
MODEL=PROJ/"models"/"traffic_yolo11n.pt"
m=YOLO(str(MODEL))
res=m.val(data=str(PROJ/"data"/"traffic_yolo"/"dataset"/"data.yaml"),imgsz=320,batch=16,device="cpu",workers=2,plots=False,project=str(PROJ/"runs"/"yolo_eval"),name="traffic_val",exist_ok=True,verbose=False)
metrics={k:float(v) for k,v in res.results_dict.items() if hasattr(v,"__float__")}
# old try1 frames: true target never visible for almost all frames; count raw YOLO detections & gate-passed detections
frames=sorted((PROJ/"results"/"runs"/"try1"/"rawframes").glob("frame_*.jpg"))
raw_hits=0; gate_hits=0; dets=0
for f in frames:
    img=cv2.imread(str(f)); r=m.predict(img,imgsz=320,conf=0.25,iou=0.5,device="cpu",verbose=False,max_det=5)[0]
    if r.boxes is not None and len(r.boxes)>0:
        raw_hits+=1; dets+=len(r.boxes)
        b=r.boxes[:]
        bch=img[:,:,0].astype(np.int16); gch=img[:,:,1].astype(np.int16); rch=img[:,:,2].astype(np.int16)
        rm=(rch>135)&(rch>gch*2.0)&(rch>bch*1.8)
        for xy in b.xyxy.cpu().numpy():
            x0,y0,x1,y1=[int(round(v)) for v in xy]; x0=max(0,x0); y0=max(0,y0); x1=min(img.shape[1],x1); y1=min(img.shape[0],y1)
            if x1>x0 and y1>y0 and rm[y0:y1,x0:x1].mean()>=0.10: gate_hits+=1
out={"val":metrics,"try1_frames":len(frames),"raw_frames_with_detection":raw_hits,"raw_detections":dets,"gate_passed_detections":gate_hits}
(PROJ/"results"/"traffic_yolo_eval.json").write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=1))
