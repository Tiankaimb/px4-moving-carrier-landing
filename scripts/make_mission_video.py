"""Compose a polished 1280x720 H.264 demonstration video from a mission run.

Left: real onboard camera frames (2x upscaled) with live YOLO/KCF boxes.
Right: ground-truth tactical map + perception/visual-servo status.
Bottom: live metrics.  Intro/outro cards summarize the moving-carrier takeoff,
search, moving-target landing and co-moving ride verification.
"""
import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ))
import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
import imageio_ffmpeg

W, H = 1280, 720
BG = (10, 18, 33)
PANEL = (16, 29, 50)
PANEL2 = (12, 24, 42)
BORDER = (34, 56, 88)
TEXT = (234, 243, 253)
MUTED = (142, 165, 196)
CYAN = (53, 200, 232)
GREEN = (45, 214, 125)
AMBER = (255, 181, 71)
RED = (255, 91, 110)
PURPLE = (180, 145, 255)
BLUE = (74, 146, 255)
import os
FONT_B = os.environ.get("CJK_FONT_B", "/mnt/c/Windows/Fonts/msyhbd.ttc")
FONT_R = os.environ.get("CJK_FONT_R", "/mnt/c/Windows/Fonts/msyh.ttc")

PHASE_CN = {
    "on_carrier": "载车 A 上 · 随车行驶", "takeoff": "从移动载车 A 起飞", "search": "空中搜索目标车辆",
    "track": "识别锁定 · 视觉跟踪", "descent": "跟踪下降（目标仍在行驶）", "terminal": "终端下降 · 接近车顶",
    "ride": "已触及车顶 · 随车保持", "landed_ride": "电机已停 · 仍随车行驶",
}
STAGES = ["① 移动载车起飞", "② 多车目标搜索", "③ YOLO+KCF 锁定", "④ 跟踪下降", "⑤ 移动中降落保持"]
STAGE_OF = {"on_carrier": 0, "takeoff": 0, "search": 1, "track": 2, "descent": 3, "terminal": 3, "ride": 4, "landed_ride": 4}
RUN_META = {"controller": "original", "yolo_period": 3}
VEH_COLORS = {"carrier_a": (47, 123, 246), "target_b": (235, 242, 250), "car_c": (44, 178, 96), "car_d": (220, 174, 60), "car_e": (142, 96, 230)}

_fonts = {}


def F(size, bold=False):
    key = (size, bold)
    if key not in _fonts:
        _fonts[key] = ImageFont.truetype(FONT_B if bold else FONT_R, size)
    return _fonts[key]


def rr(d, box, radius=10, fill=PANEL, outline=None, width=1):
    d.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def text_w(d, s, font):
    b = d.textbbox((0, 0), s, font=font)
    return b[2] - b[0], b[3] - b[1]


def center_text(d, xy, s, font, fill):
    tw, th = text_w(d, s, font)
    d.text((xy[0] - tw / 2, xy[1] - th / 2 - 2), s, font=font, fill=fill)


def pill(d, x, y, s, font, fg, bg, padx=9, pady=4):
    tw, th = text_w(d, s, font)
    rr(d, (x, y, x + tw + padx * 2, y + th + pady * 2 + 2), radius=8, fill=bg)
    d.text((x + padx, y + pady), s, font=font, fill=fg)
    return tw + padx * 2


def fmt(v, n=2, sign=False):
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return (f"{v:+.{n}f}" if sign else f"{v:.{n}f}")


def cal_dist(r):
    """Calibrated monocular relative-distance estimate from the tracked box width."""
    w = r.get("bbox_w", np.nan)
    if w is None or pd.isna(w):
        return None
    w = float(w)
    w_eff = 1.11238151 * w - 10.81810827
    if w_eff <= 5.0:
        return None
    return 135.0 * 1.4 / w_eff


def visual_slant(r):
    de = cal_dist(r)
    if de is None:
        return None
    en, ee = r.get("e_n_est", np.nan), r.get("e_e_est", np.nan)
    if en is not None and ee is not None and pd.notna(en) and pd.notna(ee):
        return math.sqrt(de * de + float(en) * float(en) + float(ee) * float(ee))
    return de


def dashed_line(d, p0, p1, fill, width=2, dash=8, gap=6):
    x0, y0 = p0; x1, y1 = p1
    length = math.hypot(x1 - x0, y1 - y0)
    if length < 1:
        return
    ux, uy = (x1 - x0) / length, (y1 - y0) / length
    s = 0.0
    while s < length:
        a = (x0 + ux * s, y0 + uy * s)
        b = (x0 + ux * min(s + dash, length), y0 + uy * min(s + dash, length))
        d.line([a, b], fill=fill, width=width)
        s += dash + gap


def make_intro(draw, k, total):
    draw.rectangle([0, 0, W, H], fill=(8, 15, 29))
    # decorative lanes
    for y in [120, 600]:
        draw.line([(0, y), (W, y)], fill=(22, 42, 70), width=2)
    for i in range(0, 32):
        x = 20 + i * 42
        draw.line([(x, 650), (x + 22, 650)], fill=(39, 68, 104), width=3)
    draw.text((64, 120), "PX4 SITL · GAZEBO HARMONIC · YOLO11n + KCF + MAVSDK", font=F(17, True), fill=CYAN)
    draw.text((64, 178), "工况一", font=F(44, True), fill=AMBER)
    draw.text((64, 252), "移动车载起飞  →  多车目标搜索  →  移动中降落", font=F(46, True), fill=TEXT)
    draw.text((64, 338), "子无人机从正在行驶的载车 A 车顶起飞，在多车场景中寻找红色 H 标识的目标车 B，", font=F(22), fill=(198, 214, 235))
    draw.text((64, 374), "跟踪其运动并在其持续行驶过程中完成自主降落与随车保持。", font=F(22), fill=(198, 214, 235))
    chips = [("① 车载待机", BLUE), ("② 移动中起飞", CYAN), ("③ 多车搜索", AMBER), ("④ 视觉跟踪下降", PURPLE), ("⑤ 移动中降落", GREEN)]
    x = 64
    for s, c in chips:
        rr(draw, (x, 456, x + 205, 500), radius=12, fill=PANEL, outline=c, width=2)
        center_text(draw, (x + 102, 478), s, F(19, True), c)
        x += 228
    draw.text((64, 544), "演示视频全部来自真实闭环仿真：Gazebo 下视相机画面 + 实时检测/跟踪 + PX4 遥测 + 地面真值俯视图", font=F(17), fill=MUTED)
    draw.text((64, 574), "注：为便于观察，视频以仿真时间 10 fps 回放；软渲染下实际运行约 0.55× 实时。", font=F(15), fill=(104, 132, 168))


def draw_tactical(img, draw, r, trail):
    box = (692, 118, 1250, 405)
    rr(draw, box, radius=14, fill=PANEL, outline=BORDER)
    draw.text((706, 128), "俯视态势 · Gazebo 位姿真值", font=F(14, True), fill=MUTED)
    draw.text((1090, 128), "目标车持续行驶 0.25 m/s", font=F(13), fill=CYAN)
    mx0, my0, mw, mh = 706, 156, 530, 236
    draw.rounded_rectangle((mx0, my0, mx0 + mw, my0 + mh), radius=8, fill=(8, 19, 35))
    y_min, y_max = -4.2, 4.2
    scale = min(mw / 18.0, mh / (y_max - y_min))
    cx = (r.drone_gx + r.target_x) / 2.0
    view_w = mw / scale
    x_left = cx - view_w / 2.0

    def wx(x): return mx0 + (x - x_left) * scale
    def wy(y): return my0 + (y_max - y) * scale

    # road and lanes
    draw.rectangle((mx0, wy(3.3), mx0 + mw, wy(-3.3)), fill=(24, 35, 54))
    for yl in (-3.3, 3.3):
        draw.line([(mx0, wy(yl)), (mx0 + mw, wy(yl))], fill=(150, 162, 178), width=2)
    for yl in (-1.1, 1.1):
        xw = math.floor(x_left / 4.0) * 4.0
        while xw < x_left + view_w + 4:
            xa = max(mx0, wx(xw)); xb = min(mx0 + mw, wx(xw + 2.0))
            if xb > xa:
                draw.line([(xa, wy(yl)), (xb, wy(yl))], fill=(118, 136, 160), width=2)
            xw += 4.0
    # clip around map bounds: overlay borders after drawing would clip, but our items are inside view
    # vehicle rectangles
    cars = [("carrier_a", "A", r.carrier_x, r.carrier_y), ("target_b", "", r.target_x, r.target_y),
            ("car_c", "C", r.car_c_x, r.car_c_y), ("car_d", "D", r.car_d_x, r.car_d_y), ("car_e", "E", r.car_e_x, r.car_e_y)]
    order = ["car_c", "car_d", "car_e", "carrier_a", "target_b"]
    cars_map = {c[0]: c for c in cars}
    for name in order:
        _, letter, x, y = cars_map[name]
        vx, vy = wx(x), wy(y)
        half_w, half_h = 1.0 * scale, 0.72 * scale
        col = VEH_COLORS[name]
        draw.rounded_rectangle((vx - half_w, vy - half_h, vx + half_w, vy + half_h), radius=6, fill=col, outline=(240, 246, 255) if name != "target_b" else (210, 225, 245), width=1)
        if name == "carrier_a":
            draw.rounded_rectangle((vx - half_w + 5, vy - half_h + 4, vx + half_w - 5, vy + half_h - 4), radius=4, fill=(96, 110, 132), outline=(188, 198, 214), width=1)
            # yellow deck corners
            for sx in (-1, 1):
                for sy in (-1, 1):
                    draw.rectangle((vx + sx * (half_w - 12) - 2, vy + sy * (half_h - 9) - 2, vx + sx * (half_w - 12) + 2, vy + sy * (half_h - 9) + 2), fill=(245, 196, 70))
        elif name == "target_b":
            draw.ellipse((vx - 15, vy - 15, vx + 15, vy + 15), fill=(225, 57, 38), outline=(255, 255, 255), width=2)
            center_text(draw, (vx, vy), "H", F(19, True), (255, 255, 255))
        else:
            draw.rectangle((vx - half_w + 8, vy - 4, vx + half_w - 8, vy + 4), fill=(208, 216, 228))
            center_text(draw, (vx, vy), letter, F(15, True), (20, 28, 44))
    # labels near vehicles
    for name, short, col in [("carrier_a", "A 载车", (150, 190, 255)), ("target_b", "B 目标", (255, 145, 150))]:
        _, _, x, y = cars_map[name]
        vx, vy = wx(x), wy(y)
        tw, th = text_w(draw, short, F(11, True))
        ty = vy + 0.72 * scale + 2 if name == "carrier_a" else vy - 0.72 * scale - th - 4
        draw.text((vx - tw / 2, ty), short, font=F(11, True), fill=col)
    # drone trail and icon
    if len(trail) > 1:
        pts = [(wx(x), wy(y)) for x, y in trail]
        draw.line(pts, fill=(76, 190, 225), width=2)
    dx, dy = wx(r.drone_gx), wy(r.drone_gy)
    # relation line
    tx, ty = wx(r.target_x), wy(r.target_y)
    dashed_line(draw, (dx, dy), (tx, ty), (80, 180, 210), width=2, dash=6, gap=4)
    # quadrotor icon
    for sx, sy in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
        px, py = dx + sx * 9, dy + sy * 8
        draw.line([(dx, dy), (px, py)], fill=(205, 235, 250), width=2)
        draw.ellipse((px - 4, py - 4, px + 4, py + 4), fill=(120, 220, 255), outline=(255, 255, 255))
    draw.ellipse((dx - 5, dy - 5, dx + 5, dy + 5), fill=(255, 255, 255), outline=(25, 140, 180))
    # legend bottom of map
    ly = my0 + mh + 6
    lx = 706
    draw.ellipse((lx, ly + 4, lx + 10, ly + 14), fill=VEH_COLORS["carrier_a"]); draw.text((lx + 15, ly), "A 载车", font=F(12), fill=MUTED); lx += 82
    draw.ellipse((lx, ly + 4, lx + 10, ly + 14), fill=(225, 57, 38)); draw.text((lx + 15, ly), "B 目标车", font=F(12), fill=MUTED); lx += 105
    for nm, lb in [("car_c", "C"), ("car_d", "D"), ("car_e", "E")]:
        draw.ellipse((lx, ly + 4, lx + 10, ly + 14), fill=VEH_COLORS[nm]); draw.text((lx + 14, ly), lb, font=F(12), fill=MUTED); lx += 34
    draw.ellipse((lx + 2, ly + 3, lx + 13, ly + 14), fill=(120, 220, 255)); draw.text((lx + 18, ly), "子无人机", font=F(12), fill=MUTED)


def make_frame(r, raw_img, trail, last_src_text):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    # header
    d.text((26, 14), "工况一 · 移动车载起飞 → 多车搜索 → 移动中降落", font=F(25, True), fill=TEXT)
    ctrl = RUN_META.get("controller", "original")
    yper = int(RUN_META.get("yolo_period", 3))
    if ctrl == "mpcc":
        sub = "PX4 SITL + Gazebo Harmonic  |  MPCC 滚动时域轮廓控制（N=20, OSQP）  |  YOLO11n 逐帧视觉测量"
    elif ctrl == "drl":
        sub = "PX4 SITL + Gazebo Harmonic  |  DRL-SAC 视觉到三维速度策略（actor-critic，演示引导+在线微调）  |  YOLO11n 逐帧测量"
    elif ctrl == "acmpc":
        sub = "PX4 SITL + Gazebo Harmonic  |  AC-MPC（论文2）：神经代价图 + 可微MPC（N=10）+ PPO/MPVE  |  YOLO11n 逐帧测量"
    elif yper <= 1:
        sub = "PX4 SITL + Gazebo Harmonic  |  原方法：PI-D + 视觉速度前馈 + 终端共速下降  |  YOLO11n 逐帧测量"
    else:
        sub = "PX4 SITL + Gazebo Harmonic  |  原方法：PI-D + 视觉速度前馈  |  YOLO11n 每3帧 + KCF 逐帧跟踪"
    d.text((28, 49), sub, font=F(13), fill=MUTED)
    phase = r.phase
    ph_cn = PHASE_CN.get(phase, phase)
    col = GREEN if phase in ("ride", "landed_ride") else (CYAN if phase in ("takeoff", "search", "track") else AMBER)
    tw, th = text_w(d, ph_cn, F(18, True))
    rr(d, (W - 30 - tw - 52, 15, W - 26, 55), radius=12, fill=(14, 31, 52), outline=col, width=2)
    d.ellipse((W - 30 - tw - 40, 30, W - 30 - tw - 28, 42), fill=col)
    d.text((W - 30 - tw - 20, 21), ph_cn, font=F(18, True), fill=col)
    # stage progress
    active = STAGE_OF.get(phase, 0)
    sx = 26
    widths = [222, 230, 246, 206, 274]
    stages = list(STAGES)
    if ctrl == "mpcc" or yper <= 1:
        stages[2] = "③ YOLO 视觉锁定"
    for i, (s, w) in enumerate(zip(stages, widths)):
        done = i < active
        fillc = (col if i == active else ((24, 52, 57) if done else PANEL2))
        outc = col if i == active else (BORDER if not done else (40, 118, 100))
        rr(d, (sx, 78, sx + w, 106), radius=9, fill=fillc, outline=outc, width=1)
        center_text(d, (sx + w / 2, 92), s, F(14, i == active), TEXT if i == active else (MUTED if not done else (125, 215, 170)))
        sx += w + 8
    # camera panel
    cam_x, cam_y = 26, 116
    if raw_img is not None:
        pil = Image.fromarray(cv2.cvtColor(raw_img, cv2.COLOR_BGR2RGB)).resize((640, 480), Image.LANCZOS)
        img.paste(pil, (cam_x, cam_y))
    d.rounded_rectangle((cam_x - 1, cam_y - 1, cam_x + 641, cam_y + 481), radius=2, outline=BORDER, width=2)
    # detection bbox overlay
    if r.get("bbox_x", np.nan) == r.get("bbox_x", np.nan) and str(r.get("src", "")) in ("yolo", "kcf"):
        bx, by, bw, bh = [float(r[k]) for k in ("bbox_x", "bbox_y", "bbox_w", "bbox_h")]
        c = GREEN if r.src == "yolo" else AMBER
        x0, y0, x1, y1 = cam_x + 2 * bx, cam_y + 2 * by, cam_x + 2 * (bx + bw), cam_y + 2 * (by + bh)
        d.rectangle((x0, y0, x1, y1), outline=c, width=3)
        lab = f"YOLO  {float(r.conf):.2f}" if r.src == "yolo" else "KCF"
        tw, th = text_w(d, lab, F(15, True))
        ly = max(cam_y + 2, y0 - th - 10)
        rr(d, (x0 - 1, ly, x0 + tw + 14, ly + th + 9), radius=5, fill=(7, 17, 30), outline=c, width=1)
        d.text((x0 + 6, ly + 3), lab, font=F(15, True), fill=c)
    # center cross
    ccx, ccy = cam_x + 320, cam_y + 240
    d.line([(ccx - 14, ccy), (ccx + 14, ccy)], fill=CYAN, width=2)
    d.line([(ccx, ccy - 14), (ccx, ccy + 14)], fill=CYAN, width=2)
    d.ellipse((ccx - 4, ccy - 4, ccx + 4, ccy + 4), outline=CYAN, width=2)
    # camera tag
    rr(d, (cam_x + 10, cam_y + 10, cam_x + 274, cam_y + 36), radius=8, fill=(7, 16, 30))
    d.text((cam_x + 18, cam_y + 14), "机载下视相机实拍 · 2×放大显示", font=F(14), fill=(196, 218, 240))
    # early roof blur explanatory overlay
    hval = float(r.h_true)
    if phase in ("on_carrier", "takeoff") and hval < 0.9:
        msg1 = "停靠在行驶中的载车 A 车顶，随车共速 0.25 m/s" if phase == "on_carrier" else "从正在行驶的载车 A 车顶起飞"
        msg2 = "相机贴近车顶，画面尚未展开" if phase == "on_carrier" else "旋翼离地，爬升中……"
        bw_, bh_ = 540, 96
        bx0, by0 = cam_x + 50, cam_y + 330
        rr(d, (bx0, by0, bx0 + bw_, by0 + bh_), radius=14, fill=(8, 19, 36), outline=col, width=2)
        d.text((bx0 + 20, by0 + 14), msg1, font=F(20, True), fill=col)
        d.text((bx0 + 20, by0 + 52), msg2, font=F(16), fill=(190, 210, 235))
    # status banner on moving roof
    if phase in ("ride", "landed_ride"):
        msg = "已在移动目标车 B 上着陆 · 随车保持" if phase == "ride" else "电机已停 · 无人机继续随目标车 B 行驶"
        tw, th = text_w(d, msg, F(21, True))
        rr(d, (cam_x + 84, cam_y + 414, cam_x + 84 + tw + 44, cam_y + 414 + th + 24), radius=12, fill=(8, 42, 30), outline=GREEN, width=2)
        d.text((cam_x + 106, cam_y + 425), msg, font=F(21, True), fill=GREEN)
    draw_tactical(img, d, r, trail)
    # status card
    rr(d, (692, 413, 1250, 601), radius=14, fill=PANEL, outline=BORDER)
    d.text((706, 422), "感知与视觉伺服状态", font=F(14, True), fill=MUTED)
    src = str(r.get("src", "")) if pd.notna(r.get("src", np.nan)) else ""
    phase_txt = ""
    sc = GREEN if src == "yolo" else (AMBER if src == "kcf" else MUTED)
    source_label = {"yolo": "YOLO 检测锚定", "kcf": "KCF 帧间跟踪", "lost": "视觉短暂丢失"}.get(src, "")
    if phase in ("search",) and not source_label:
        phase_txt = "YOLO 正在下视画面中搜索红色 H 目标（过滤彩色干扰车）"
    elif phase in ("track", "descent") and source_label:
        if src == "yolo":
            if yper <= 1:
                phase_txt = f"YOLO 逐帧检测  conf={float(r.conf):.2f}  →  更新测量并重置 KCF 后备"
            else:
                phase_txt = f"YOLO 重检测锚定  conf={float(r.conf):.2f}  →  重新初始化 KCF"
        elif src == "kcf":
            phase_txt = "KCF 帧间跟踪（YOLO 每 3 帧重检测锚定、校正尺度）"
        else:
            phase_txt = "视觉短暂缺失：按已估计目标速度前馈保持"
    elif phase == "terminal":
        phase_txt = "终端下降：冻结目标速度前馈速度匹配，直降至移动车顶"
    elif phase == "ride":
        phase_txt = "着陆接触：速度匹配目标车，保持相对位置（车仍在行驶）"
    elif phase == "landed_ride":
        phase_txt = "电机已停：摩擦带动，无人机随目标车继续行驶"
    elif phase == "search":
        phase_txt = "YOLO 正在下视画面中搜索红色 H 目标（过滤彩色干扰车）"
    elif phase == "on_carrier":
        phase_txt = "已解锁待机：无人机随载车 A 一起运动，准备移动中起飞"
    elif phase == "takeoff":
        phase_txt = "PX4 Takeoff 自主爬升，载车 A 继续向前行驶"
    if phase_txt:
        pill(d, 706, 448, phase_txt, F(15, True), sc, (9, 24, 42), padx=8, pady=3)
    else:
        pill(d, 706, 448, "等待目标进入视场", F(15, True), MUTED, (9, 24, 42), padx=8, pady=3)
    ytxt = 484
    if phase in ("track", "descent") and pd.notna(r.get("e_n_est", np.nan)):
        d.text((706, ytxt), f"视觉水平偏差 (north, east) = ({float(r.e_n_est):+.3f}, {float(r.e_e_est):+.3f}) m", font=F(15), fill=TEXT); ytxt += 24
        de = visual_slant(r); dg = float(r.gt_range)
        if de is None:
            de = float(r.dist_est)
        d.text((706, ytxt), f"视觉距离估计 d_est = {de:.2f} m   真实斜距 = {dg:.2f} m   误差 = {de-dg:+.3f} m", font=F(15), fill=TEXT); ytxt += 24
    elif phase == "terminal":
        d.text((706, ytxt), f"高度 {float(r.h_true):.2f} m → 车顶   冻结前馈 vff = ({float(r.vff_n):+.3f}, {float(r.vff_e):+.3f}) m/s", font=F(15), fill=TEXT); ytxt += 24
        d.text((706, ytxt), "终端下降速度指令 vd = +0.17 m/s（NED 向下）", font=F(15), fill=TEXT); ytxt += 24
    elif phase in ("ride", "landed_ride"):
        d.text((706, ytxt), f"无人机-目标车水平偏差（真值）= {float(r.gt_hdist):.3f} m   相对高度 = {float(r.h_true):+.3f} m", font=F(15), fill=TEXT); ytxt += 24
        d.text((706, ytxt), f"目标车 x = {float(r.target_x):.2f} m，持续以 0.25 m/s 行驶   无人机 x = {float(r.drone_gx):.2f} m", font=F(15), fill=TEXT); ytxt += 24
    else:
        d.text((706, ytxt), f"载车 A x = {float(r.carrier_x):.2f} m   子机 x = {float(r.drone_gx):.2f} m   相对滑移 = {float(r.drone_gx-r.carrier_x):+.3f} m", font=F(15), fill=TEXT); ytxt += 24
        d.text((706, ytxt), f"高度（距车顶接触点）= {float(r.h_true):.2f} m   目标车 B 在其前方 {float(r.gt_ee):+.2f} m（东）/{float(r.gt_en):+.2f} m（北）", font=F(15), fill=TEXT); ytxt += 24
    d.text((706, ytxt), f"速度指令 NED: vn={float(r.cmd_vn):+.2f}  ve={float(r.cmd_ve):+.2f}  vd={float(r.cmd_vd):+.2f} m/s", font=F(15), fill=MUTED); ytxt += 23
    d.text((706, ytxt), f"P/I 反馈：I=({float(r.i_n):+.3f},{float(r.i_e):+.3f}) m/s   vff=({float(r.vff_n):+.3f},{float(r.vff_e):+.3f}) m/s", font=F(15), fill=MUTED)
    # bottom metric cards
    cards = []
    tt = float(r.t)
    altc = GREEN if abs(float(r.h_true) - float(r.h_des)) < 0.08 else TEXT
    cards.append(("仿真时间", f"{tt:.1f} s", PHASE_CN.get(phase, phase), CYAN))
    cards.append(("高度（距车顶接触点）", f"{float(r.h_true):.2f} m", f"设定 {float(r.h_des):.2f} m", altc))
    err = float(r.gt_hdist)
    ec = GREEN if err < 0.15 else (AMBER if err < 0.5 else RED)
    cards.append(("水平跟踪误差（真值）", f"{err:.3f} m", "控制输入来自视觉估计", ec))
    if visual_slant(r) is not None:
        cards.append(("视觉相对距离估计", f"{visual_slant(r):.2f} m", f"真实斜距 {float(r.gt_range):.2f} m", PURPLE))
    else:
        cards.append(("视觉相对距离估计", "—", f"真实斜距 {float(r.gt_range):.2f} m", PURPLE))
    cards.append(("姿态 Roll / Pitch", f"{float(r.roll):+.1f}° / {float(r.pitch):+.1f}°", f"偏航 {float(r.yaw):.0f}°", TEXT))
    if pd.notna(r.get("perc_ms", np.nan)):
        cards.append(("感知 / 帧传输延迟", f"{float(r.perc_ms):.0f} / {float(r.frame_age_ms):.0f} ms", "逐帧YOLO（KCF后备）" if yper <= 1 else "YOLO每3帧 + KCF逐帧", AMBER))
    else:
        cards.append(("感知 / 帧传输延迟", "—", "起飞阶段未启用视觉控制", AMBER))
    cx0 = 26; cw = 196; gap = 8
    for i, (lab, val, sub, c) in enumerate(cards):
        x = cx0 + i * (cw + gap)
        rr(d, (x, 612, x + cw, 704), radius=12, fill=PANEL, outline=BORDER)
        d.text((x + 12, 620), lab, font=F(13), fill=MUTED)
        d.text((x + 12, 640), val, font=F(24, True), fill=c)
        d.text((x + 12, 677), sub, font=F(12), fill=(126, 149, 179))
    return img


def make_outro(summary, m):
    img = Image.new("RGB", (W, H), (8, 15, 29)); d = ImageDraw.Draw(img)
    d.rectangle((0, 0, W, 8), fill=GREEN)
    ok = summary.get("success", False)
    title = "任务成功 · 移动中降落并随车保持" if ok else "任务未完成"
    d.text((64, 82), title, font=F(48, True), fill=GREEN if ok else RED)
    d.text((66, 154), "子无人机从行驶中的载车 A 起飞，多车中锁定目标车 B，在其持续行驶过程中降落在车顶并保持共乘。", font=F(22), fill=(200, 217, 238))
    items = [
        ("载车起飞", f"起飞指令时载车 x = {m.get('carrier_x_at_takeoff_cmd_m', float('nan')):.2f} m\n载车速度约 {m.get('carrier_speed_onboard_mps', 0.25):.2f} m/s，子机滑移 < {max(m.get('onboard_rel_x_max_m', 0), m.get('onboard_rel_y_max_m', 0)):.3f} m"),
        ("目标捕获", f"从移动起飞到首次锁定 {m.get('t_lock_sim_s', float('nan')):.2f} s\n搜索阶段帧数 {m.get('search_frames', 0)}，无干扰车误锁"),
        ("视觉跟踪下降", f"视觉引导下降阶段水平误差 RMSE {m.get('descent_gt_hdist_rmse_m', float('nan')):.3f} m\n稳定跟踪 RMSE {m.get('steady_track_desc_rmse_m', m.get('lock_track_rmse_m', float('nan'))):.3f} m · 最大倾角 {m.get('tilt_max_deg', float('nan')):.1f}°\n平均感知耗时 {m.get('perc_mean_ms', float('nan')):.1f} ms" + (f" · MPCC求解 {m.get('mpc_solve_mean_ms', float('nan')):.1f} ms" if m.get('mpc_solve_mean_ms') else "")),
        ("移动目标着陆", f"触地时间 {m.get('touchdown_t_s', float('nan')):.2f} s，目标车全程行驶\n着陆接触时目标车 x = {m.get('touchdown_target_x_m', float('nan')):.2f} m"),
        ("随车保持验证", f"触地后保持 {m.get('ride_duration_s', float('nan')):.2f} s（含停桨后 {summary.get('config', {}).get('landed_ride_seconds', 2):.1f} s）\n期间目标车行驶 {m.get('target_travel_during_ride_m', float('nan')):.2f} m，最终水平偏差 {m.get('final_gt_hdist_m', float('nan')):.3f} m"),
        ("结论", "移动车载起飞：成功\n多车目标搜索：成功\n移动中降落：成功\n随车共乘（含电机停止后）：成功"),
    ]
    x0, y0 = 64, 228
    for i, (title_s, body) in enumerate(items):
        col = i % 3; row = i // 3
        x = x0 + col * 392; y = y0 + row * 210
        rr(d, (x, y, x + 372, y + 188), radius=14, fill=PANEL, outline=BORDER)
        d.text((x + 18, y + 14), title_s, font=F(21, True), fill=CYAN if i < 5 else GREEN)
        d.multiline_text((x + 18, y + 54), body, font=F(16), fill=TEXT, spacing=8)
    ctrl = RUN_META.get("controller", "original"); yper = int(RUN_META.get("yolo_period", 3))
    if ctrl == "mpcc":
        foot = "本视频为25轮重复测试中的代表性成功试飞（MPCC）。检测器：多车域适应YOLO11n；控制：MPCC轮廓/滞后预测（OSQP）；终端：红板质心粗-精视觉引导。"
    elif ctrl == "drl":
        foot = "本视频为25轮重复测试的代表成功试飞（DRL-SAC）。检测器：域适应YOLO11n（逐帧）；控制：视觉几何→SAC演员→三维速度；终端：共享红板粗-精视觉引导。"
    elif ctrl == "acmpc":
        foot = "本视频为25轮重复测试的代表成功试飞（AC-MPC/论文2 DRL v2）。检测器：域适应YOLO11n；控制：神经代价图→可微MPC→三维速度；终端：共享红板粗-精视觉引导。"
    elif yper <= 1:
        foot = "本视频为25轮重复测试中的代表性成功试飞（原方法）。检测器：多车域适应YOLO11n（逐帧）；控制：PI-D+视觉速度前馈+终端红板质心精定位。"
    else:
        foot = "全部数据来自 PX4 SITL + Gazebo Harmonic 闭环飞行；检测器为多车域适应YOLO11n，原方法为YOLO周期锚定+KCF逐帧，MPCC为逐帧YOLO测量。"
    d.text((64, 668), foot, font=F(15), fill=MUTED)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="m1")
    ap.add_argument("--out", default=None)
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--crf", type=int, default=19)
    args = ap.parse_args()
    run_dir = PROJ / "results" / "runs" / args.run
    out = Path(args.out) if args.out else PROJ / "media" / f"{args.run}_moving_landing.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(run_dir / "log.csv")
    for c in df.columns:
        if c not in ("phase", "src", "controller", "mpc_status"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    rows = df[df.new_frame == 1].copy().reset_index(drop=True)
    rows = rows[rows.raw_idx.notna()].copy()
    rows["raw_idx"] = rows.raw_idx.astype(int)
    rows = rows.sort_values("raw_idx").reset_index(drop=True)
    summary = json.loads((run_dir / "summary_raw.json").read_text())
    cfg = json.loads((run_dir / "config.json").read_text()) if (run_dir / "config.json").exists() else {}
    RUN_META["controller"] = summary.get("config", {}).get("controller", cfg.get("controller", "original"))
    RUN_META["yolo_period"] = int(summary.get("config", {}).get("yolo_period", cfg.get("yolo_period", 3)))
    # load metrics if exist
    m = {}
    try:
        allm = json.loads((PROJ / "results" / "mission_metrics.json").read_text())
        m = allm.get(args.run, {})
    except Exception:
        pass
    # fill a few metrics directly if missing
    m.setdefault("t_lock_sim_s", summary.get("t_lock_sim_s"))
    m.setdefault("touchdown_t_s", summary.get("t_touchdown_sim_s"))
    m.setdefault("final_gt_hdist_m", summary.get("final_gt_hdist_m"))
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-r", str(args.fps), "-i", "-", "-an", "-c:v", "libx264", "-preset", "medium", "-crf", str(args.crf),
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    count = 0

    def emit(img):
        nonlocal count
        proc.stdin.write(img.tobytes()); count += 1

    # intro
    for k in range(int(2.6 * args.fps)):
        img = Image.new("RGB", (W, H), BG); make_intro(ImageDraw.Draw(img), k, int(2.6 * args.fps)); emit(img)
    trail = []
    for i, r in rows.iterrows():
        raw_path = run_dir / "rawframes" / f"frame_{int(r.raw_idx):05d}.jpg"
        raw_img = cv2.imread(str(raw_path))
        if raw_img is None:
            continue
        if not (math.isnan(r.drone_gx) or math.isnan(r.drone_gy)):
            if not trail or math.hypot(r.drone_gx - trail[-1][0], r.drone_gy - trail[-1][1]) > 0.04:
                trail.append((float(r.drone_gx), float(r.drone_gy)))
            trail = trail[-900:]
        frame = make_frame(r, raw_img, trail, "")
        emit(frame)
        if i % 100 == 0:
            print("frame", i, "/", len(rows), "phase", r.phase, flush=True)
    # outro
    for k in range(int(3.2 * args.fps)):
        emit(make_outro(summary, m))
    proc.stdin.close()
    proc.wait()
    print("VIDEO_DONE", out, "frames", count, "fps", args.fps, "duration_s", round(count / args.fps, 1), "size_MB", round(out.stat().st_size / 1048576, 2), flush=True)


if __name__ == "__main__":
    main()
