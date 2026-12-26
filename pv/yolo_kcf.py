"""YOLO detector + KCF tracker fusion for the landing pad.

- YOLO (fine-tuned YOLO11n) is run periodically (every ``yolo_period`` frames) and
  whenever the KCF track is lost.
- KCF (OpenCV contrib, multi-channel HOG/CN correlation filter) updates the box on
  every camera frame in between YOLO detections.
- Each fresh YOLO detection (re)initialises KCF with the detected box, so the
  scale change during descent is handled by periodic YOLO re-detection while KCF
  provides high-rate motion continuity and lets the controller run at camera rate.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np
from ultralytics import YOLO

IMG_W, IMG_H = 320, 240
HFOV_RAD = 1.74
FOCAL_PX = (IMG_W / 2.0) / np.tan(HFOV_RAD / 2.0)  # 270.0 px for 640 px width / 1.74 rad HFOV
PAD_SIZE_M = 1.4


@dataclass
class TrackOutput:
    ok: bool = False
    bbox: tuple | None = None            # fused x,y,w,h in pixels
    source: str = "lost"                 # 'yolo' | 'kcf' | 'lost'
    conf: float = 0.0
    yolo_bbox: tuple | None = None       # present when YOLO ran on this frame and found target
    kcf_bbox: tuple | None = None        # raw KCF output on this frame (if updated)
    yolo_ran: bool = False
    t_yolo_ms: float = 0.0
    t_kcf_ms: float = 0.0
    total_ms: float = 0.0


class YoloKcfTracker:
    def __init__(self, model_path: str, imgsz: int = 320, conf: float = 0.25,
                 yolo_period: int = 3, device: str = "cpu", kcf_detect_thresh: float = 0.30):
        self.model = YOLO(model_path)
        self.imgsz = imgsz
        self.conf_thresh = conf
        self.last_conf = 0.0
        self.yolo_period = max(1, int(yolo_period))
        self.device = device
        params = cv2.TrackerKCF_Params()
        params.detect_thresh = kcf_detect_thresh
        params.sigma = 0.2
        params.interp_factor = 0.075
        params.resize = True
        params.max_patch_size = 65536
        params.compressed_size = 2
        self.params = params
        self.reset()

    def reset(self):
        self.tracker = None
        self.bbox = None                    # x,y,w,h
        self.frame_index = 0
        self.last_source = "lost"
        self.last_yolo_frame = -999
        self.lost_frames = 0

    # ---------------- YOLO ----------------
    def detect(self, frame: np.ndarray, conf: float | None = None, imgsz: int | None = None):
        t0 = time.perf_counter()
        res = self.model.predict(frame, imgsz=imgsz or self.imgsz, conf=self.conf_thresh if conf is None else conf,
                                 iou=0.5, device=self.device, verbose=False, max_det=5)[0]
        best = None
        boxes = res.boxes
        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            # Appearance verification gate: a real target contains a substantial red-H pad area.
            # This rejects leftover false positives on colored roofs in the multi-vehicle clutter.
            fh, fw = frame.shape[:2]
            bch = frame[:, :, 0].astype(np.int16); gch = frame[:, :, 1].astype(np.int16); rch = frame[:, :, 2].astype(np.int16)
            redmask = (rch > 135) & (rch > gch * 2.0) & (rch > bch * 1.8)
            min_frac = getattr(self, "min_red_fraction", 0.10)
            for k in np.argsort(-confs):
                x0, y0, x1, y1 = [float(v) for v in xyxy[k]]
                ix0, iy0 = max(0, int(round(x0))), max(0, int(round(y0)))
                ix1, iy1 = min(fw, int(round(x1))), min(fh, int(round(y1)))
                if ix1 - ix0 < 4 or iy1 - iy0 < 4:
                    continue
                red_frac = float(redmask[iy0:iy1, ix0:ix1].mean())
                if red_frac >= min_frac:
                    best = (x0, y0, x1 - x0, y1 - y0, float(confs[k]))
                    break
        ms = (time.perf_counter() - t0) * 1000.0
        return best, ms

    # ---------------- KCF ----------------
    def _init_kcf(self, frame, bbox):
        x, y, w, h = bbox
        rect = (int(round(x)), int(round(y)), max(4, int(round(w))), max(4, int(round(h))))
        tr = cv2.TrackerKCF_create(self.params)
        tr.init(frame, rect)
        self.tracker = tr
        self.bbox = (float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3]))

    def _update_kcf(self, frame):
        if self.tracker is None:
            return None, 0.0
        t0 = time.perf_counter()
        try:
            ok, box = self.tracker.update(frame)
        except cv2.error:
            ok, box = False, None
        ms = (time.perf_counter() - t0) * 1000.0
        if not ok or box is None:
            return None, ms
        x, y, w, h = [float(v) for v in box]
        # Clamp to the image and reject sizes incompatible with the physical pad.
        if w < 12 or h < 12 or w > IMG_W * 1.25 or h > IMG_H * 1.25:
            return None, ms
        x = min(max(x, 0.0), IMG_W - 1.0)
        y = min(max(y, 0.0), IMG_H - 1.0)
        return (x, y, w, h), ms

    @staticmethod
    def _plausible(prev, new):
        if prev is None or new is None:
            return True
        px, py, pw, ph = prev
        nx, ny, nw, nh = new
        w_ratio = nw / max(pw, 1e-6)
        h_ratio = nh / max(ph, 1e-6)
        if not (0.7 <= w_ratio <= 1.43 and 0.7 <= h_ratio <= 1.43):
            return False
        if abs(nx - px) > 0.25 * IMG_W + abs(nw - pw) or abs(ny - py) > 0.25 * IMG_H + abs(nh - ph):
            return False
        return True

    # ---------------- Fused YOLO + KCF ----------------
    def process(self, frame: np.ndarray, force_yolo: bool = False) -> TrackOutput:
        t_start = time.perf_counter()
        self.frame_index += 1
        out = TrackOutput()
        due = force_yolo or self.tracker is None or (self.frame_index - self.last_yolo_frame) >= self.yolo_period

        det = None
        if due:
            det, out.t_yolo_ms = self.detect(frame)
            out.yolo_ran = True
            if det is not None:
                out.yolo_bbox = det[:4]

        if det is not None:
            bbox = det[:4]
            self.last_conf = det[4]
            self._init_kcf(frame, bbox)
            self.last_yolo_frame = self.frame_index
            self.last_source = "yolo"
            self.lost_frames = 0
            out.ok, out.bbox, out.source = True, bbox, "yolo"
            out.conf = det[4]
            out.kcf_bbox = bbox
            # initialisation itself is cheap; report it as KCF time 0
        else:
            prev = self.bbox
            kbox, out.t_kcf_ms = self._update_kcf(frame)
            out.kcf_bbox = kbox
            if kbox is not None and self._plausible(prev, kbox):
                self.bbox = kbox
                out.ok, out.bbox, out.source = True, kbox, "kcf"
                self.last_source = "kcf"
                self.lost_frames = 0
            else:
                # KCF lost (or YOLO missed on a scheduled frame and KCF also failed).
                self.tracker = None
                self.lost_frames += 1
                self.last_source = "lost"

                # If YOLO was not yet run this frame, try an immediate re-detection.
                if not out.yolo_ran:
                    det2, y_ms = self.detect(frame)
                    out.yolo_ran = True
                    out.t_yolo_ms += y_ms
                    if det2 is not None:
                        out.yolo_bbox = det2[:4]
                        self._init_kcf(frame, det2[:4])
                        self.last_yolo_frame = self.frame_index
                        self.last_source = "yolo"
                        self.lost_frames = 0
                        out.ok, out.bbox, out.source, out.conf = True, det2[:4], "yolo", det2[4]
                        self.last_conf = det2[4]
                        out.kcf_bbox = det2[:4]
                    else:
                        out.ok, out.bbox, out.source = False, None, "lost"
                elif det is None and self.last_source == "lost":
                    # Scheduled YOLO already missed and no KCF state is available.
                    if out.yolo_ran and self.tracker is None:
                        out.ok, out.bbox, out.source = False, None, "lost"
                else:
                    # Scheduled YOLO missed but KCF had a box; if KCF update failed here we report lost.
                    out.ok, out.bbox, out.source = False, None, "lost"
                    self.tracker = None

        out.total_ms = (time.perf_counter() - t_start) * 1000.0
        return out

    # ---------------- measurements from a box ----------------
    @staticmethod
    def box_measurements(bbox):
        """Return (u, v, w_px, h_px, distance_est_m) for x,y,w,h box."""
        x, y, w, h = bbox
        u, v = x + w / 2.0, y + h / 2.0
        w_mean = 0.5 * (w + h)
        dist = FOCAL_PX * PAD_SIZE_M / max(w_mean, 1e-6)
        return u, v, w, h, dist

    @staticmethod
    def pixel_offset_to_ned(bbox, h_fallback: float | None = None):
        """Convert a pad box to estimated ground offset (north_m, east_m) from the drone.

        Calibrated from 214 labelled Gazebo samples with the vehicle heading held
        constant: north_offset = -(u-cx) * h / f, east_offset = -(v-cy) * h / f.
        h is estimated from the apparent pad width (pinhole model).
        """
        u, v, w, h, dist = YoloKcfTracker.box_measurements(bbox)
        h_use = dist if (w < 0.82 * IMG_W and h < 0.90 * IMG_H and w > 12 and h > 12) else (h_fallback if h_fallback else dist)
        north = -(u - (IMG_W - 1) / 2.0) * h_use / FOCAL_PX
        east = -(v - (IMG_H - 1) / 2.0) * h_use / FOCAL_PX
        return north, east, u, v, dist, h_use
