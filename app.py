"""
PipeSentinel AI — Robotic Pipeline Inspection System (single-file Streamlit app)
=================================================================================
Pipeline:
  1. CNN detector/segmenter (PyTorch U-Lite)  -> corrosion, crack, joint, valve, foreign object
  2. ANN severity scorer (MLP)                -> size + confidence + location + repeated observations
  3. GRU track stabilizer                     -> smooths tracks across frames, predicts visibility / re-observation
  4. Track IDs, frame->distance mapping, defect timeline, severity dashboard, report export (HTML/JSON/CSV)

The app self-calibrates on boot (fast CPU training on procedurally generated labeled pipe imagery),
then IMMEDIATELY starts a live demo: built-in sample run (auto), webcam, or uploaded video.

Run:
    pip install -r requirements.txt
    streamlit run app.py
"""

import base64
import json
import math
import os
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timedelta

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F

# =====================================================================
# Global configuration
# =====================================================================
SEED = 20260819
SIM_FPS = 24
INFER_W, INFER_H = 256, 144
CROP = 64
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(SEED)

CLASSES = ["background", "corrosion", "crack", "joint", "valve", "foreign_object"]
CLASS_LABEL = {1: "Corrosion", 2: "Crack", 3: "Joint", 4: "Valve", 5: "Foreign Object"}
CLASS_COLORS = {1: (0, 140, 255), 2: (90, 90, 255), 3: (255, 198, 62),
                4: (124, 217, 65), 5: (235, 107, 224)}
CLASS_PLOTLY = {"Corrosion": "#ff8c1a", "Crack": "#ff5a5a", "Joint": "#3ec6ff",
                "Valve": "#41d97c", "Foreign Object": "#e06bff"}
DEFECT_CLASSES = {1, 2, 5}

GRADE_HEX = {"Critical": "#ff4d4f", "Major": "#ffa940", "Minor": "#ffd666", "Watch": "#7bd88f"}


def grade_of(s):
    return "Critical" if s >= 75 else "Major" if s >= 50 else "Minor" if s >= 25 else "Watch"


def hex2bgr(h):
    h = h.lstrip("#")
    return (int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16))


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def to_tensor(img_bgr):
    t = torch.from_numpy(np.ascontiguousarray(img_bgr.transpose(2, 0, 1))).float() / 255.0
    t = (t - 0.5) / 0.5
    return t.unsqueeze(0).to(DEVICE)


def box_iou(a, b):
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    iw = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    ih = max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    union = max(1e-6, (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter)
    return inter / union


def _jd(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


# =====================================================================
# Procedural pipe painters (shared by training-crop generator & video sim)
# =====================================================================
def paint_pipe_bg(img, rng):
    h, w = img.shape[:2]
    t = np.arange(h, dtype=np.float32)
    yy = np.abs(t - (h - 1) * 0.5) / max((h - 1) * 0.5, 1e-3)
    bright = 1.0 - 0.52 * yy ** 1.5
    base = 168.0 * bright
    img[..., 0] = base[:, None] * 1.04
    img[..., 1] = base[:, None]
    img[..., 2] = base[:, None] * 0.93
    for _ in range(int(rng.integers(1, 4))):
        x = int(rng.integers(0, w))
        wd = int(rng.integers(1, 3))
        shade = float(rng.integers(-28, 20))
        img[:, x:min(w, x + wd)] += shade
    img += rng.normal(0, 5, img.shape).astype(np.float32)


def paint_corrosion(img, mask, rng, cx, cy, scale):
    base_r = max(3.0, 9.0 * float(scale) * float(rng.uniform(0.7, 1.4)))
    for _ in range(int(rng.integers(4, 9))):
        ang = float(rng.uniform(0, 2 * np.pi))
        dd = float(rng.uniform(0, base_r * 1.1))
        ox = int(cx + np.cos(ang) * dd)
        oy = int(cy + np.sin(ang) * dd * 0.75)
        r = max(2, int(float(rng.uniform(0.3, 0.85)) * base_r))
        col = (float(rng.integers(38, 72)), float(rng.integers(72, 112)), float(rng.integers(140, 198)))
        cv2.circle(img, (ox, oy), r, col, -1, cv2.LINE_AA)
        if mask is not None:
            cv2.circle(mask, (ox, oy), r, 1.0, -1)
    h, w = img.shape[:2]
    br = int(base_r)
    for _ in range(int(rng.integers(6, 16))):
        px = int(cx + rng.integers(-br, br + 1))
        py = int(cy + rng.integers(-max(1, int(br * 0.8)), max(1, int(br * 0.8)) + 1))
        if 0 <= px < w and 0 <= py < h:
            cv2.circle(img, (px, py), int(rng.integers(1, 3)), (24.0, 38.0, 52.0), -1)


def paint_crack(img, mask, rng, cx, cy, scale):
    nseg = int(rng.integers(5, 9))
    step = max(3.0, 5.0 * float(scale))
    ang = float(rng.uniform(0, np.pi))
    x, y, pts = float(cx), float(cy), []
    for _ in range(nseg):
        pts.append([x, y])
        ang += float(rng.uniform(-0.75, 0.75))
        x += np.cos(ang) * step
        y += np.sin(ang) * step * 0.8
    arr = np.array(pts, np.int32)
    cv2.polylines(img, [arr + np.array([[1, 1]], np.int32)], False, (172, 170, 165), 1, cv2.LINE_AA)
    cv2.polylines(img, [arr], False, (14, 14, 18), 1, cv2.LINE_AA)
    if mask is not None:
        cv2.polylines(mask, [arr], False, 1.0, 2)


def paint_joint(img, mask, rng, cx, scale):
    h, w = img.shape[:2]
    bw = max(5, int(12 * float(scale)))
    x0 = int(cx - bw / 2)
    x0c, x1c = max(0, x0), min(w, x0 + bw)
    if x1c > x0c:
        img[:, x0c:x1c] *= 0.55
        img[:, x0c:x1c] += (6, 6, 8)
        if x0c > 0:
            img[:, x0c - 1] += 38
        if x1c < w:
            img[:, min(w - 1, x1c)] += 30
        n_b = max(3, h // 26)
        for yyb in np.linspace(8, h - 8, n_b):
            cxc = int((x0c + x1c) / 2)
            cv2.circle(img, (cxc, int(yyb)), max(1, int(2 * float(scale) * 0.9)), (55, 58, 62), -1)
            cv2.circle(img, (cxc, int(yyb)), max(1, int(2 * float(scale) * 0.9)), (150, 150, 155), 1)
        if mask is not None:
            mask[:, x0c:x1c] = 1.0


def paint_valve(img, mask, rng, cx, cy, scale):
    bw, bh = int(30 * scale), int(20 * scale)
    x0, y0 = int(cx - bw / 2), int(cy - bh / 2)
    cv2.ellipse(img, (int(cx), int(cy + bh * 0.7)), (int(bw * 0.75), int(bh * 0.35)), 0, 0, 360, (30, 30, 32), -1)
    cv2.rectangle(img, (x0, y0), (x0 + bw, y0 + bh), (70, 74, 80), -1)
    cv2.rectangle(img, (x0, y0), (x0 + bw, y0 + bh), (140, 142, 148), 1)
    cv2.rectangle(img, (x0 - 4, y0 - 3), (x0 + 3, y0 + bh + 3), (58, 60, 66), -1)
    cv2.rectangle(img, (x0 + bw - 3, y0 - 3), (x0 + bw + 4, y0 + bh + 3), (58, 60, 66), -1)
    top_y = y0 - int(10 * scale)
    cv2.line(img, (int(cx), y0), (int(cx), top_y), (90, 92, 98), max(1, int(2 * scale)))
    rw = max(3, int(8 * scale))
    cv2.circle(img, (int(cx), top_y), rw, (52, 52, 178), max(1, int(1.5 * scale * 0.6)))
    cv2.line(img, (int(cx) - rw, top_y), (int(cx) + rw, top_y), (52, 52, 178), 1)
    cv2.line(img, (int(cx), top_y - rw), (int(cx), top_y + rw), (52, 52, 178), 1)
    if mask is not None:
        cv2.rectangle(mask, (x0 - 5, top_y - rw), (x0 + bw + 5, y0 + bh + 5), 1.0, -1)


def paint_foreign(img, mask, rng, cx, cy, scale):
    kind = int(rng.integers(0, 3))
    cv2.ellipse(img, (int(cx), int(cy + int(7 * scale))), (int(13 * scale), int(4 * scale)), 0, 0, 360, (34, 34, 38), -1)
    if kind == 0:  # rock / debris
        pts = []
        for i in range(7):
            ang = 2 * np.pi * i / 7 + float(rng.uniform(-0.2, 0.2))
            r = float(rng.uniform(5, 10)) * scale
            pts.append([cx + np.cos(ang) * r, cy + np.sin(ang) * r * 0.8])
        pts = np.array(pts, np.int32)
        col = (float(rng.integers(80, 110)), float(rng.integers(85, 115)), float(rng.integers(95, 125)))
        cv2.fillPoly(img, [pts], col)
        cv2.polylines(img, [pts], True, (150, 150, 155), 1)
        if mask is not None:
            cv2.fillPoly(mask, [pts], 1.0)
    elif kind == 1:  # plastic scrap
        wdt = float(rng.uniform(14, 22)) * scale
        hgt = float(rng.uniform(8, 14)) * scale
        box = cv2.boxPoints(((float(cx), float(cy)), (wdt, hgt), float(rng.uniform(0, 90)))).astype(np.int32)
        cv2.fillPoly(img, [box], (48, 210, 235))
        cv2.polylines(img, [box], True, (30, 120, 150), 1)
        if mask is not None:
            cv2.fillPoly(mask, [box], 1.0)
    else:  # rag
        for _ in range(4):
            ox = int(cx + rng.integers(-6, 7) * scale)
            oy = int(cy + rng.integers(-4, 5) * scale)
            ax = max(3, int(rng.uniform(5, 9) * scale))
            ay = max(2, int(rng.uniform(3, 5) * scale))
            cv2.ellipse(img, (ox, oy), (ax, ay), float(rng.uniform(0, 180)), 0, 360, (188, 188, 182), -1)
            if mask is not None:
                cv2.ellipse(mask, (ox, oy), (ax, ay), 0, 0, 360, 1.0, -1)


# =====================================================================
# Synthetic labeled dataset generator (for on-boot calibration)
# =====================================================================
def gen_crop_dataset(rng, per_class=96):
    n = 6 * per_class
    X = np.zeros((n, 3, CROP, CROP), np.float32)
    Y = np.zeros(n, np.int64)
    S = np.zeros((n, CROP // 2, CROP // 2), np.int64)
    idx = 0
    for c in range(6):
        for _ in range(per_class):
            img = np.zeros((CROP, CROP, 3), np.float32)
            paint_pipe_bg(img, rng)
            mask = np.zeros((CROP, CROP), np.float32)
            if c == 1:
                paint_corrosion(img, mask, rng, rng.uniform(18, 46), rng.uniform(18, 46), rng.uniform(0.7, 1.35))
            elif c == 2:
                paint_crack(img, mask, rng, rng.uniform(16, 48), rng.uniform(16, 48), rng.uniform(0.9, 1.6))
            elif c == 3:
                paint_joint(img, mask, rng, rng.uniform(14, 50), rng.uniform(0.8, 1.4))
            elif c == 4:
                paint_valve(img, mask, rng, rng.uniform(22, 42), rng.uniform(26, 42), rng.uniform(0.75, 1.25))
            elif c == 5:
                paint_foreign(img, mask, rng, rng.uniform(20, 44), rng.uniform(20, 44), rng.uniform(0.8, 1.4))
            img = np.clip(img, 0, 255)
            X[idx] = (img.transpose(2, 0, 1) / 255.0 - 0.5) / 0.5
            Y[idx] = c
            m_small = cv2.resize(mask, (CROP // 2, CROP // 2), interpolation=cv2.INTER_AREA)
            S[idx] = (m_small > 0.4).astype(np.int64) * c
            idx += 1
    return torch.from_numpy(X), torch.from_numpy(Y), torch.from_numpy(S)


# =====================================================================
# Procedural inspection-run video simulator (built-in sample source)
# =====================================================================
class PipeSim:
    W, H = 480, 270
    PPM = 240.0
    WORLD_LEN = 26.0

    def __init__(self, seed=11):
        rng = np.random.default_rng(seed)
        self.rng_noise = np.random.default_rng(seed + 99)
        self.base = self._base(rng)
        self.specks = self._specks(rng)
        self.objs = self._world(rng)

    def _base(self, rng):
        H, W = self.H, self.W
        t = np.arange(H, dtype=np.float32)
        yy = np.abs(t - (H - 1) * 0.5) / ((H - 1) * 0.5)
        bright = 1.0 - 0.5 * yy ** 1.5
        base = 172 * bright
        img = np.zeros((H, W, 3), np.float32)
        img[..., 0] = base[:, None] * 1.05
        img[..., 1] = base[:, None]
        img[..., 2] = base[:, None] * 0.92
        for _ in range(26):
            x = int(rng.integers(0, W))
            wd = int(rng.integers(1, 4))
            img[:, x:min(W, x + wd)] += float(rng.integers(-24, 18))
        xs = np.linspace(-1, 1, W)[None, :]
        ys = np.linspace(-1, 1, H)[:, None]
        r = np.sqrt(xs * xs * 0.72 + ys * ys)
        vig = np.clip(1.0 - 0.55 * np.clip(r - 0.55, 0, None) ** 1.7, 0.35, 1.0)
        img *= vig[..., None]
        img += rng.normal(0, 4, img.shape)
        return np.clip(img, 0, 255)

    def _specks(self, rng):
        return [(float(rng.uniform(0, self.W)), float(rng.uniform(0, self.H)),
                 float(rng.integers(-26, 16)), float(rng.uniform(0.5, 1.0)),
                 float(rng.uniform(0.55, 1.0))) for _ in range(150)]

    def _world(self, rng):
        objs = []
        for d in np.arange(1.0, self.WORLD_LEN, 2.0):
            objs.append(dict(kind="joint", d=float(d), y=0, scale=float(rng.uniform(0.9, 1.3)),
                             seed=int(rng.integers(0, 10 ** 9))))
        for d in (4.7, 12.6, 20.8):
            objs.append(dict(kind="valve", d=float(d), y=int(rng.integers(90, 190)),
                             scale=float(rng.uniform(1.0, 1.5)), seed=int(rng.integers(0, 10 ** 9))))
        for _ in range(6):
            objs.append(dict(kind="corrosion", d=float(rng.uniform(1.5, self.WORLD_LEN - 1)),
                             y=int(rng.integers(70, 210)), scale=float(rng.uniform(0.9, 1.7)),
                             seed=int(rng.integers(0, 10 ** 9))))
        for _ in range(5):
            objs.append(dict(kind="crack", d=float(rng.uniform(1.5, self.WORLD_LEN - 1)),
                             y=int(rng.integers(70, 210)), scale=float(rng.uniform(1.0, 1.8)),
                             seed=int(rng.integers(0, 10 ** 9))))
        for _ in range(4):
            objs.append(dict(kind="foreign", d=float(rng.uniform(1.5, self.WORLD_LEN - 1)),
                             y=int(rng.integers(80, 215)), scale=float(rng.uniform(0.9, 1.5)),
                             seed=int(rng.integers(0, 10 ** 9))))
        return objs

    def render(self, dist):
        H, W = self.H, self.W
        img = self.base.copy()
        for x0, y0, sh, r, par in self.specks:
            x = int((x0 - dist * self.PPM * par) % W)
            cv2.circle(img, (x, int(y0)), max(1, int(r)), (sh, sh, sh), -1)
        for o in self.objs:
            delta = ((o["d"] - dist + self.WORLD_LEN / 2) % self.WORLD_LEN) - self.WORLD_LEN / 2
            x = W / 2 + delta * self.PPM
            if x < -90 or x > W + 90:
                continue
            rng = np.random.default_rng(o["seed"])
            if o["kind"] == "joint":
                paint_joint(img, None, rng, x, o["scale"])
            elif o["kind"] == "valve":
                paint_valve(img, None, rng, x, o["y"], o["scale"])
            elif o["kind"] == "corrosion":
                paint_corrosion(img, None, rng, x, o["y"], o["scale"])
            elif o["kind"] == "crack":
                paint_crack(img, None, rng, x, o["y"], o["scale"])
            else:
                paint_foreign(img, None, rng, x, o["y"], o["scale"])
        ph = (dist % 9.0) / 9.0
        if 0.55 < ph < 0.82:  # passing occluder shadow -> challenges the GRU tracker
            q = (ph - 0.55) / 0.27
            cxo = int(W * (1.15 - 1.3 * q))
            cyo = H // 2 + int(10 * np.sin(q * 6.0))
            m = np.zeros((H, W), np.float32)
            cv2.ellipse(m, (cxo, cyo), (95, 150), 0, 0, 360, 1.0, -1)
            m = cv2.GaussianBlur(m, (51, 51), 0) * 0.86
            img = img * (1 - m[..., None]) + 10 * m[..., None]
        gain = 0.93 + 0.05 * np.sin(dist * 9.1) + 0.02 * np.sin(dist * 23.7)
        img = img * gain + self.rng_noise.normal(0, 2.4, (H, W, 1))
        img = np.clip(img, 0, 255).astype(np.uint8)
        dx = float(1.2 * np.sin(dist * 7.3))
        dy = float(2.0 * np.sin(dist * 5.1) + 1.0 * np.sin(dist * 11.3))
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        return cv2.warpAffine(img, M, (W, H), borderMode=cv2.BORDER_REPLICATE)


# =====================================================================
# Neural models
# =====================================================================
class PipeNet(nn.Module):
    """Compact CNN: shared encoder + classification head + segmentation head."""

    def __init__(self, n_classes=6, base=12):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(3, base, 3, 2, 1), nn.BatchNorm2d(base), nn.ReLU(),
            nn.Conv2d(base, base * 2, 3, 2, 1), nn.BatchNorm2d(base * 2), nn.ReLU(),
            nn.Conv2d(base * 2, base * 3, 3, 2, 1), nn.BatchNorm2d(base * 3), nn.ReLU(),
        )
        self.cls = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(base * 3, n_classes))
        self.seg = nn.Sequential(
            nn.ConvTranspose2d(base * 3, base * 2, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(base * 2, n_classes, 4, 2, 1),
        )

    def forward(self, x):
        f = self.enc(x)
        return self.cls(f), self.seg(f)


class SeverityANN(nn.Module):
    """MLP that maps size + confidence + location + repeat stats -> severity 0..100."""

    def __init__(self, in_dim=14):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, 32), nn.ReLU(),
                                 nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, x):
        return torch.sigmoid(self.net(x)) * 100.0


class TrackGRU(nn.Module):
    """GRU over per-frame observation vectors -> smoothed position + visibility forecast."""

    def __init__(self, in_dim=12, hid=28):
        super().__init__()
        self.gru = nn.GRU(in_dim, hid, batch_first=True)
        self.fc_pos = nn.Linear(hid, 4)
        self.fc_vis = nn.Linear(hid, 1)


# =====================================================================
# Training-data generators + trainers (fast CPU calibration)
# =====================================================================
def gen_sev_dataset(rng, n=2600):
    feats = np.zeros((n, 14), np.float32)
    tar = np.zeros(n, np.float32)
    W = np.array([0, 1.0, 1.05, 0.35, 0.32, 0.85], np.float32)
    for i in range(n):
        c = int(rng.choice([1, 2, 3, 4, 5], p=[0.30, 0.27, 0.15, 0.12, 0.16]))
        area = float(rng.beta(1.7, 11.0)) * 0.35
        aspect = float(rng.uniform(0.25, 3.0))
        conf = float(rng.uniform(0.35, 0.99))
        cx, cy = float(rng.uniform(0.05, 0.95)), float(rng.uniform(0.08, 0.92))
        oh = np.zeros(6)
        oh[c] = 1
        reobs = int(rng.integers(0, 7))
        rep = min(reobs / 4.0, 1.0)
        size = min(1.35, math.sqrt(area) / 0.22)
        centrality = max(0.0, 1.0 - min(1.0, (abs(cx - 0.5) + abs(cy - 0.5)) * 1.5))
        sev = 100 * W[c] * (0.58 * min(size, 1.0) + 0.22 * conf + 0.10 * centrality + 0.10 * rep)
        sev += 12 * max(0.0, size - 1.0)
        feats[i] = np.concatenate([[area, aspect, conf, cx, cy], oh, [float(rng.random()), rep, float(rng.random())]])
        tar[i] = float(np.clip(sev + rng.normal(0, 3), 0, 100))
    return torch.from_numpy(feats), torch.from_numpy(tar)


def gen_track_sequences(rng, n=150, L=22):
    X = np.zeros((n, L, 12), np.float32)
    P = np.zeros((n, L, 4), np.float32)
    V = np.zeros((n, L), np.float32)
    for s in range(n):
        cls = int(rng.integers(1, 6))
        cx, cy = float(rng.uniform(0.3, 0.85)), float(rng.uniform(0.2, 0.8))
        vx = -float(rng.uniform(0.006, 0.02))
        vy = float(rng.uniform(-0.004, 0.004))
        w, h = float(rng.uniform(0.05, 0.2)), float(rng.uniform(0.05, 0.2))
        gap = int(rng.integers(0, 6))
        gs = int(rng.integers(5, L - 7)) if gap > 0 else -1
        oh = np.zeros(6, np.float32)
        oh[cls] = 1
        for t in range(L):
            cx += vx
            cy += vy
            in_gap = gs >= 0 and gs <= t < gs + gap
            vis = 0.0 if in_gap else 1.0
            conf = 0.0 if in_gap else float(rng.uniform(0.6, 0.98))
            X[s, t, :6] = [cx, cy, w, h, conf, vis]
            X[s, t, 6:] = oh
            P[s, t] = [cx, cy, w, h]
            V[s, t] = vis
    return torch.from_numpy(X), torch.from_numpy(P), torch.from_numpy(V)


def train_cnn(model, X, Y, S, epochs=4, bs=32, cb=None):
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    lossf = nn.CrossEntropyLoss()
    model.train()
    n = len(X)
    total = epochs * ((n + bs - 1) // bs)
    step = 0
    hist = []
    for _ in range(epochs):
        idx = torch.randperm(n, device=X.device)
        el, nb = 0.0, 0
        for i in range(0, n, bs):
            b = idx[i:i + bs]
            logits, seg = model(X[b])
            loss = lossf(logits, Y[b]) + lossf(seg, S[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            el += loss.item()
            nb += 1
            step += 1
            if cb:
                cb(step / total)
        hist.append(el / max(nb, 1))
    return hist


def train_severity(model, fx, ty, epochs=60, bs=128, cb=None):
    opt = torch.optim.Adam(model.parameters(), lr=8e-3)
    lossf = nn.MSELoss()
    model.train()
    n = len(fx)
    hist = []
    for ep in range(epochs):
        idx = torch.randperm(n, device=fx.device)
        el, nb = 0.0, 0
        for i in range(0, n, bs):
            b = idx[i:i + bs]
            loss = lossf(model(fx[b]).squeeze(-1), ty[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            el += loss.item()
            nb += 1
        hist.append(el / max(nb, 1))
        if cb:
            cb((ep + 1) / epochs)
    return hist


def train_gru(model, SX, SP, SV, epochs=14, bs=16, cb=None):
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    mse, bce = nn.MSELoss(), nn.BCEWithLogitsLoss()
    model.train()
    n = len(SX)
    hist = []
    for ep in range(epochs):
        idx = torch.randperm(n, device=SX.device)
        el, nb = 0.0, 0
        for i in range(0, n, bs):
            b = idx[i:i + bs]
            out, _ = model.gru(SX[b])
            pos = model.fc_pos(out[:, :-1])
            vis = model.fc_vis(out[:, :-1]).squeeze(-1)
            loss = mse(pos, SP[b, 1:]) + 1.2 * bce(vis, SV[b, 1:])
            opt.zero_grad()
            loss.backward()
            opt.step()
            el += loss.item()
            nb += 1
        hist.append(el / max(nb, 1))
        if cb:
            cb((ep + 1) / epochs)
    return hist


# ---------------------------------------------------------------------
# Model boot: plain trainer + process-level memo (NO st.cache_resource,
# and NO Streamlit widget calls inside -> avoids CacheReplayClosureError)
# ---------------------------------------------------------------------
_MODEL_STORE = {}


def train_all_models(progress_cb=None):
    """Train CNN + ANN + GRU. Pure Python/PyTorch — no Streamlit calls here."""
    def prog(frac, msg=None):
        if progress_cb is not None:
            try:
                progress_cb(frac, msg)
            except Exception:
                pass

    torch.manual_seed(SEED)
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 2)))
    rng = np.random.default_rng(SEED)

    prog(0.05, "generating labeled pipe imagery…")
    X, Y, S = gen_crop_dataset(rng, per_class=96)
    X, Y, S = X.to(DEVICE), Y.to(DEVICE), S.to(DEVICE)

    prog(0.10, "training CNN detector / segmenter…")
    cnn = PipeNet().to(DEVICE)
    hist_c = train_cnn(cnn, X, Y, S, epochs=4, cb=lambda f: prog(0.10 + 0.38 * f))

    prog(0.50, "calibrating severity ANN…")
    ann = SeverityANN().to(DEVICE)
    fx, ty = gen_sev_dataset(np.random.default_rng(SEED + 1))
    hist_a = train_severity(ann, fx.to(DEVICE), ty.to(DEVICE), cb=lambda f: prog(0.50 + 0.14 * f))

    prog(0.66, "training GRU track stabilizer…")
    gru = TrackGRU().to(DEVICE)
    SX, SP, SV = gen_track_sequences(np.random.default_rng(SEED + 2))
    hist_g = train_gru(gru, SX.to(DEVICE), SP.to(DEVICE), SV.to(DEVICE),
                       cb=lambda f: prog(0.66 + 0.28 * f))

    cnn.eval(); ann.eval(); gru.eval()
    prog(0.97, "compiling inspection engine…")
    meta = dict(device=str(DEVICE), cnn_params=n_params(cnn), ann_params=n_params(ann),
                gru_params=n_params(gru), cnn_loss=round(hist_c[-1], 4),
                ann_mse=round(hist_a[-1], 3), gru_loss=round(hist_g[-1], 4))
    prog(1.0, "ready — starting live demo.")
    return {"cnn": cnn, "ann": ann, "gru": gru, "meta": meta}


def get_models(progress_cb=None):
    """Process-level memoized model factory (survives reruns & sessions in-process)."""
    if "models" in _MODEL_STORE:
        return _MODEL_STORE["models"]
    models = train_all_models(progress_cb)
    _MODEL_STORE["models"] = models
    return models


# =====================================================================
# Inference: segmentation-driven proposals + crop classification
# =====================================================================
@dataclass
class Det:
    cls: int
    x0: float
    y0: float
    x1: float
    y1: float
    conf: float


def nms(dets, iou_thr=0.5):
    kept = []
    for c in range(1, 6):
        ds = sorted([d for d in dets if d.cls == c], key=lambda d: -d.conf)
        sel = []
        for d in ds:
            if all(box_iou((d.x0, d.y0, d.x1, d.y1), (s.x0, s.y0, s.x1, s.y1)) < iou_thr for s in sel):
                sel.append(d)
        kept.extend(sel)
    return kept


def detect_frame(models, frame_bgr, conf_thr, seg_thr, min_area=16):
    cnn = models["cnn"]
    small = cv2.resize(frame_bgr, (INFER_W, INFER_H))
    with torch.no_grad():
        _, seg = cnn(to_tensor(small))
    probs = F.softmax(seg[0], 0)
    labels = probs.argmax(0).cpu().numpy().astype(np.uint8)
    probs_np = probs.cpu().numpy()
    pmax = probs_np.max(0)
    H, W = frame_bgr.shape[:2]
    sx, sy = W / INFER_W, H / INFER_H
    dets = []
    for c in range(1, 6):
        m = ((labels == c) & (probs_np[c] >= seg_thr)).astype(np.uint8) * 255
        ncc, _, stats, _ = cv2.connectedComponentsWithStats(m, 8)
        for k in range(1, ncc):
            if stats[k, cv2.CC_STAT_AREA] < min_area:
                continue
            bx, by = stats[k, cv2.CC_STAT_LEFT], stats[k, cv2.CC_STAT_TOP]
            bw, bh = stats[k, cv2.CC_STAT_WIDTH], stats[k, cv2.CC_STAT_HEIGHT]
            x0, y0 = max(0, 2 * bx - 4), max(0, 2 * by - 4)
            x1, y1 = min(INFER_W, 2 * (bx + bw) + 4), min(INFER_H, 2 * (by + bh) + 4)
            crop = small[y0:y1, x0:x1]
            if crop.size == 0:
                continue
            crop = cv2.resize(crop, (CROP, CROP))
            with torch.no_grad():
                lg, _ = cnn(to_tensor(crop))
                p = torch.softmax(lg[0], 0).cpu().numpy()
            cb = int(1 + np.argmax(p[1:]))
            conf = float(p[cb])
            if conf >= conf_thr:
                dets.append(Det(cb, x0 * sx, y0 * sy, x1 * sx, y1 * sy, conf))
    return nms(dets), labels, pmax


# =====================================================================
# GRU-stabilized tracker with persistent finding IDs
# =====================================================================
@dataclass
class Track:
    tid: int
    cls: int = 0
    bbox: tuple = None
    disp_box: tuple = None
    conf: float = 0.0
    hidden: torch.Tensor = None
    pos_norm: np.ndarray = None
    pred_norm: np.ndarray = None
    vis_p: float = 1.0
    severity: float = 0.0
    sev_ema: float = 0.0
    first_frame: int = 0
    first_dist: float = 0.0
    last_frame: int = 0
    last_dist: float = 0.0
    obs: int = 0
    reobs: int = 0
    miss: int = 0
    low_vis: int = 0
    state: str = "active"
    snapshot: str = ""


class Tracker:
    def __init__(self, models, is_sim=True, world_len=26.0):
        self.models = models
        self.tracks = []
        self.next_id = 1
        self.is_sim = is_sim
        self.world_len = world_len
        self.events = []
        self.max_miss = 22
        self.reobs_window = 2600 if is_sim else 700

    def _new_hidden(self):
        return torch.zeros(1, 1, self.models["gru"].gru.hidden_size).to(DEVICE)

    def _gru_step(self, h, vec):
        gru = self.models["gru"]
        xt = torch.from_numpy(vec.astype(np.float32)).view(1, 1, -1).to(DEVICE)
        with torch.no_grad():
            out, hn = gru.gru(xt, h)
            pos = gru.fc_pos(out[0, -1]).cpu().numpy()
            vis = torch.sigmoid(gru.fc_vis(out[0, -1])).item()
        return hn, pos, vis

    def _pred_box(self, t, W, H):
        if t.pred_norm is None:
            return t.bbox if t.bbox is not None else (0, 0, 1, 1)
        cx, cy, bw, bh = [float(v) for v in t.pred_norm]
        return (max(0.0, (cx - bw / 2) * W), max(0.0, (cy - bh / 2) * H),
                min(W - 1.0, (cx + bw / 2) * W), min(H - 1.0, (cy + bh / 2) * H))

    def _emit(self, frame_idx, dist, t, etype):
        self.events.append(dict(frame=frame_idx, dist=round(dist, 2), id=f"F-{t.tid:03d}",
                                cls=CLASS_LABEL.get(t.cls, "?"), type=etype, sev=round(float(t.severity), 1)))
        if len(self.events) > 500:
            self.events = self.events[-500:]

    def _sev_feat(self, t, W, H, dist):
        x0, y0, x1, y1 = t.bbox
        area = ((x1 - x0) * (y1 - y0)) / max(1.0, W * H)
        aspect = (x1 - x0) / max(1e-3, (y1 - y0))
        cx, cy = (x0 + x1) / 2 / W, (y0 + y1) / 2 / H
        oh = [1.0 if i == t.cls else 0.0 for i in range(6)]
        dn = (dist % self.world_len) / self.world_len if self.is_sim else min(1.0, dist / 60.0)
        rep = min(t.reobs / 4.0, 1.0)
        age = min(1.0, t.obs / 120.0)
        return np.array([area, aspect, t.conf, cx, cy, *oh, dn, rep, age], np.float32)

    def _create(self, d, frame, frame_idx, dist, W, H):
        t = Track(tid=self.next_id)
        self.next_id += 1
        t.cls = d.cls
        t.bbox = (d.x0, d.y0, d.x1, d.y1)
        t.disp_box = t.bbox
        t.conf = d.conf
        t.hidden = self._new_hidden()
        t.pos_norm = np.array([(d.x0 + d.x1) / 2 / W, (d.y0 + d.y1) / 2 / H,
                               (d.x1 - d.x0) / W, (d.y1 - d.y0) / H], np.float32)
        t.pred_norm = t.pos_norm.copy()
        t.first_frame = t.last_frame = frame_idx
        t.first_dist = t.last_dist = dist
        t.obs = 1
        x0, y0, x1, y1 = [int(v) for v in t.bbox]
        pad = int(0.35 * max(1, max(x1 - x0, y1 - y0)))
        crop = frame[max(0, y0 - pad):min(H, y1 + pad), max(0, x0 - pad):min(W, x1 + pad)]
        if crop.size:
            ok, buf = cv2.imencode(".jpg", cv2.resize(crop, (112, 112)), [cv2.IMWRITE_JPEG_QUALITY, 72])
            if ok:
                t.snapshot = base64.b64encode(buf.tobytes()).decode()
        self.tracks.append(t)
        return t

    def _find_reobs(self, d, frame_idx, dist, W, H):
        best, best_score = None, 0.0
        for t in self.tracks:
            if t.state != "closed" or t.cls != d.cls or t.bbox is None:
                continue
            if self.is_sim:
                dd = abs(((dist - t.last_dist + self.world_len / 2) % self.world_len) - self.world_len / 2)
                if dd > 1.2 or (frame_idx - t.last_frame) > self.reobs_window:
                    continue
                score = 1.0 - dd / 1.2
            else:
                if frame_idx - t.last_frame > self.reobs_window:
                    continue
                pb = t.bbox
                iou = box_iou((d.x0, d.y0, d.x1, d.y1), pb)
                cdist = math.hypot(((d.x0 + d.x1) / 2 - (pb[0] + pb[2]) / 2) / W,
                                   ((d.y0 + d.y1) / 2 - (pb[1] + pb[3]) / 2) / H)
                if iou < 0.10 and cdist > 0.14:
                    continue
                score = iou + (0.14 - cdist)
            if score > best_score:
                best_score, best = score, t
        return best

    def _step_track(self, t, d, frame_idx, dist, W, H, sev_model, stabilize):
        oh = np.zeros(6, np.float32)
        oh[t.cls] = 1.0
        if d is not None:
            cx, cy = (d.x0 + d.x1) / 2 / W, (d.y0 + d.y1) / 2 / H
            bw, bh = (d.x1 - d.x0) / W, (d.y1 - d.y0) / H
            vec = np.concatenate([[cx, cy, bw, bh, d.conf, 1.0], oh])
        else:
            cx, cy, bw, bh = [float(v) for v in (t.pos_norm if t.pos_norm is not None else (0.5, 0.5, 0.1, 0.1))]
            vec = np.concatenate([[cx, cy, bw, bh, 0.0, 0.0], oh])
        t.hidden, pred, t.vis_p = self._gru_step(t.hidden, vec)
        t.pred_norm = np.clip(pred.astype(np.float32), 0.02, 0.98)
        if d is not None:
            t.miss, t.low_vis, t.state = 0, 0, "active"
            t.conf = 0.65 * (t.conf or d.conf) + 0.35 * d.conf
            nb = (d.x0, d.y0, d.x1, d.y1)
            t.bbox = nb if t.bbox is None else tuple(0.55 * a + 0.45 * b for a, b in zip(t.bbox, nb))
            t.disp_box = (tuple(0.6 * a + 0.4 * b for a, b in zip(t.bbox, self._pred_box(t, W, H)))
                          if stabilize else t.bbox)
            t.pos_norm = np.array([cx, cy, bw, bh], np.float32)
            t.obs += 1
            t.last_frame, t.last_dist = frame_idx, dist
            feat = self._sev_feat(t, W, H, dist)
            with torch.no_grad():
                sv = float(sev_model(torch.from_numpy(feat).unsqueeze(0).to(DEVICE)).item())
            t.sev_ema = sv if t.sev_ema <= 0 else 0.7 * t.sev_ema + 0.3 * sv
            t.severity = t.sev_ema
        else:
            t.miss += 1
            t.state = "occluded"
            t.pos_norm = t.pred_norm
            if stabilize:
                t.disp_box = self._pred_box(t, W, H)
            t.low_vis = t.low_vis + 1 if t.vis_p < 0.3 else 0
            if t.miss >= self.max_miss or t.low_vis >= 9:
                t.state = "closed"
                self._emit(frame_idx, dist, t, "closed")

    def update(self, dets, frame, frame_idx, dist, W, H, sev_model, stabilize=True):
        cand = [t for t in self.tracks if t.state != "closed"]
        matches, used = {}, set()
        for c in range(1, 6):
            d_idx = [i for i, d in enumerate(dets) if d.cls == c]
            t_list = [t for t in cand if t.cls == c]
            if not d_idx or not t_list:
                continue
            pairs = []
            for i in d_idx:
                d = dets[i]
                for t in t_list:
                    iou = box_iou((d.x0, d.y0, d.x1, d.y1), self._pred_box(t, W, H))
                    if iou >= 0.10:
                        pairs.append((iou, i, t))
            pairs.sort(key=lambda z: z[0], reverse=True)
            for iou, i, t in pairs:
                if i in matches or id(t) in used:
                    continue
                matches[i] = t
                used.add(id(t))
        pending = []
        for i, d in enumerate(dets):
            if i in matches:
                continue
            rt = self._find_reobs(d, frame_idx, dist, W, H)
            if rt is not None:
                rt.state, rt.reobs, rt.miss, rt.low_vis = "active", rt.reobs + 1, 0, 0
                matches[i] = rt
                pending.append((rt, "reobs"))
            else:
                nt = self._create(d, frame, frame_idx, dist, W, H)
                matches[i] = nt
                pending.append((nt, "new"))
        det_of = {id(t): dets[i] for i, t in matches.items()}
        for t in self.tracks:
            if t.state in ("active", "occluded"):
                self._step_track(t, det_of.get(id(t)), frame_idx, dist, W, H, sev_model, stabilize)
        for t, etype in pending:
            self._emit(frame_idx, dist, t, etype)
        closed = [t for t in self.tracks if t.state == "closed"]
        if len(closed) > 280:
            rem = {id(t) for t in closed[:len(closed) - 280]}
            self.tracks = [t for t in self.tracks if id(t) not in rem]


# =====================================================================
# Inspection engine (source handling + per-frame pipeline)
# =====================================================================
class Engine:
    def __init__(self, models, source="sample", video_path=None, speed=0.30, loop=True, seed=11):
        self.models, self.source, self.speed, self.loop = models, source, speed, loop
        self.frame_idx = 0
        self.history = []
        self.ended = False
        self.last_frame = None
        self.last_labels = None
        self.last_pmax = None
        self.last_dets = []
        self.fps_ema = 0.0
        if source == "sample":
            self.sim, self.cap, self.fps = PipeSim(seed=seed), None, SIM_FPS
        else:
            self.sim = None
            self.cap = cv2.VideoCapture(video_path if source == "video" else 0)
            if not self.cap.isOpened():
                raise RuntimeError("Webcam unavailable" if source == "webcam" else "Cannot open video file")
            fps = self.cap.get(cv2.CAP_PROP_FPS)
            self.fps = fps if fps and 5 < fps < 120 else 30.0
            if source == "webcam":
                ok = False
                for _ in range(8):
                    ret, _ = self.cap.read()
                    if ret:
                        ok = True
                        break
                    time.sleep(0.05)
                if not ok:
                    self.cap.release()
                    raise RuntimeError("Webcam returned no frames")
        self.tracker = Tracker(models, is_sim=(source == "sample"), world_len=PipeSim.WORLD_LEN)

    def distance(self):
        return self.frame_idx / self.fps * self.speed

    def grab(self):
        if self.sim is not None:
            return self.sim.render(self.distance())
        ret, fr = self.cap.read()
        if not ret:
            if self.loop and self.source == "video":
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, fr = self.cap.read()
            if not ret:
                return None
        return fr

    def step(self, conf_thr=0.45, seg_thr=0.38, stabilize=True):
        if self.ended:
            return
        t0 = time.perf_counter()
        fr = self.grab()
        if fr is None:
            self.ended = True
            return
        self.frame_idx += 1
        dist = self.distance()
        dets, labels, pmax = detect_frame(self.models, fr, conf_thr, seg_thr)
        H, W = fr.shape[:2]
        self.tracker.update(dets, fr, self.frame_idx, dist, W, H, self.models["ann"], stabilize)
        if self.frame_idx % 6 == 0:
            act = [t for t in self.tracker.tracks if t.state != "closed"]
            sev = float(np.mean([t.severity for t in act])) if act else 0.0
            self.history.append(dict(d=round(dist, 2), active=len(act), sev=sev, dets=len(dets)))
            if len(self.history) > 700:
                self.history = self.history[-700:]
        dt = time.perf_counter() - t0
        inst = 1.0 / max(dt, 1e-4)
        self.fps_ema = inst if not self.fps_ema else 0.9 * self.fps_ema + 0.1 * inst
        self.last_frame, self.last_labels, self.last_pmax, self.last_dets = fr, labels, pmax, dets

    def findings(self):
        return sorted([t for t in self.tracker.tracks if t.obs > 0], key=lambda t: t.tid)

    def release(self):
        if getattr(self, "cap", None) is not None:
            self.cap.release()


# =====================================================================
# Overlay rendering (boxes, masks, HUD, status)
# =====================================================================
def _label(out, x, y, text, col):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
    cv2.rectangle(out, (x, y - th - 6), (x + tw + 4, y), col, -1)
    cv2.putText(out, text, (x + 2, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)


def draw_hud(out, eng):
    H, W = out.shape[:2]
    sh = 34
    out[H - sh:] = (out[H - sh:].astype(np.float32) * 0.35 + np.array([12, 16, 26]) * 0.65).astype(np.uint8)
    cam = eng.distance()
    start, span = cam - 3.0, 10.0
    for m in range(int(math.floor(start)), int(start + span) + 2):
        x = int((m - start) / span * W)
        if 0 <= x < W:
            cv2.line(out, (x, H - sh + 6), (x, H - sh + (12 if m % 5 == 0 else 9)), (120, 140, 170), 1)
            if m % 5 == 0:
                cv2.putText(out, f"{m}m", (x + 2, H - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (150, 170, 200), 1, cv2.LINE_AA)
    for f in eng.findings():
        if start <= f.first_dist <= start + span:
            x = int((f.first_dist - start) / span * W)
            col = hex2bgr(GRADE_HEX[grade_of(f.severity)])
            r = int(3 + f.severity / 40)
            cv2.circle(out, (x, H - sh + 16), r, col, -1, cv2.LINE_AA)
            if f.reobs > 0:
                cv2.circle(out, (x, H - sh + 16), r + 2, (255, 255, 255), 1, cv2.LINE_AA)
    cx = int((cam - start) / span * W)
    cv2.polylines(out, [np.array([[cx - 5, H - 2], [cx + 5, H - 2], [cx, H - sh + 20]], np.int32)],
                  True, (90, 200, 255), 1, cv2.LINE_AA)


def annotate(eng, show_mask, show_boxes, show_hud):
    fr = eng.last_frame
    if fr is None:
        return None
    out = fr.copy()
    H, W = out.shape[:2]
    if show_mask and eng.last_labels is not None:
        lab, pm = eng.last_labels, eng.last_pmax
        ov = np.zeros((lab.shape[0], lab.shape[1], 3), np.uint8)
        for c in range(1, 6):
            ov[(lab == c) & (pm >= 0.35)] = CLASS_COLORS[c]
        big = cv2.resize(ov, (W, H), interpolation=cv2.INTER_NEAREST)
        mbig = cv2.resize((lab > 0).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
        blend = cv2.addWeighted(out, 0.62, big, 0.38, 0)
        out[mbig] = blend[mbig]
    if show_boxes:
        for t in eng.tracker.tracks:
            if t.state == "closed" or t.disp_box is None:
                continue
            x0, y0, x1, y1 = [int(v) for v in t.disp_box]
            col = CLASS_COLORS.get(t.cls, (200, 200, 200))
            th = 2 if t.state == "active" else 1
            cv2.rectangle(out, (x0, y0), (x1, y1), col, th)
            _label(out, x0, max(12, y0 - 2),
                   f"F-{t.tid:03d} {CLASS_LABEL.get(t.cls, '?')} {t.severity:.0f} ({grade_of(t.severity)})", col)
            sub = f"conf {t.conf:.2f} | vis-next {t.vis_p * 100:.0f}% | obs {t.obs}" + (" | REOBS" if t.reobs else "")
            if t.state == "occluded":
                sub += " [occluded → GRU coasting]"
            cv2.putText(out, sub, (x0, min(H - 40, y1 + 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (235, 240, 255), 1, cv2.LINE_AA)
    n_act = len([t for t in eng.tracker.tracks if t.state != "closed"])
    ov2 = out.copy()
    cv2.rectangle(ov2, (6, 6), (330, 46), (10, 14, 22), -1)
    cv2.addWeighted(ov2, 0.55, out, 0.45, 0, out)
    cv2.putText(out, f"{eng.source.upper()} | FRAME {eng.frame_idx:05d} | DIST {eng.distance():.2f} m",
                (12, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (140, 220, 255), 1, cv2.LINE_AA)
    cv2.putText(out, f"DET {len(eng.last_dets)} | TRACKS {n_act} | AI {eng.fps_ema:.1f} FPS",
                (12, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (200, 230, 255), 1, cv2.LINE_AA)
    if show_hud:
        draw_hud(out, eng)
    return out


# =====================================================================
# Report exports
# =====================================================================
def build_report_html(eng):
    finds = sorted(eng.findings(), key=lambda t: -t.severity)
    gen = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    gcnt = {"Critical": 0, "Major": 0, "Minor": 0, "Watch": 0}
    ccnt = {}
    for t in finds:
        gcnt[grade_of(t.severity)] += 1
        ccnt[CLASS_LABEL[t.cls]] = ccnt.get(CLASS_LABEL[t.cls], 0) + 1
    css = ("body{font-family:'Segoe UI',Arial,sans-serif;background:#0e1420;color:#e6ebf5;margin:28px}"
           "h1{color:#7fb2ff}h2{color:#9fc3ff;border-bottom:1px solid #24304a;padding-bottom:5px}"
           "table{border-collapse:collapse;margin:10px 0}td,th{border:1px solid #26334b;padding:6px 9px;font-size:13px}"
           "th{background:#16202f}.chip{background:#16202f;border:1px solid #2b3a55;border-radius:8px;"
           "padding:4px 10px;margin:0 6px 6px 0;display:inline-block}")
    p = ["<!doctype html><html><head><meta charset='utf'>",
         f"<title>PipeSentinel Inspection Report</title><style>{css}</style></head><body>",
         "<h1>🛰️ PipeSentinel AI — Pipeline Inspection Report</h1>",
         f"<p><span class='chip'>Generated: {gen}</span><span class='chip'>Source: {eng.source}</span>"
         f"<span class='chip'>Frames: {eng.frame_idx}</span><span class='chip'>Distance: {eng.distance():.2f} m</span>"
         f"<span class='chip'>Findings: {len(finds)}</span></p><h2>Severity summary</h2><p>"]
    for g in ["Critical", "Major", "Minor", "Watch"]:
        p.append(f"<span class='chip' style='border-color:{GRADE_HEX[g]};color:{GRADE_HEX[g]}'>{g}: {gcnt[g]}</span>")
    p.append("</p><h2>Findings by class</h2><table><tr>")
    for k in ccnt:
        p.append(f"<th>{k}</th>")
    p.append("</tr><tr>")
    for k in ccnt:
        p.append(f"<td>{ccnt[k]}</td>")
    p.append("</tr></table>")
    p.append("<h2>Findings</h2><table><tr><th>Snapshot</th><th>ID</th><th>Class</th><th>Severity</th>"
             "<th>Grade</th><th>Conf</th><th>Obs</th><th>Re-obs</th><th>First (m)</th><th>Last (m)</th><th>Status</th></tr>")
    for t in finds[:80]:
        img = f"<img src='data:image/jpeg;base64,{t.snapshot}' width='84' style='border-radius:6px'/>" if t.snapshot else "—"
        g = grade_of(t.severity)
        p.append(f"<tr><td>{img}</td><td>F-{t.tid:03d}</td><td>{CLASS_LABEL[t.cls]}</td>"
                 f"<td style='color:{GRADE_HEX[g]};font-weight:bold'>{t.severity:.1f}</td><td>{g}</td>"
                 f"<td>{t.conf:.2f}</td><td>{t.obs}</td><td>{t.reobs}</td>"
                 f"<td>{t.first_dist:.2f}</td><td>{t.last_dist:.2f}</td><td>{t.state}</td></tr>")
    p.append("</table><h2>Recent events</h2><table><tr><th>Distance</th><th>Finding</th>"
             "<th>Class</th><th>Event</th><th>Severity</th></tr>")
    for e in eng.tracker.events[-25:][::-1]:
        p.append(f"<tr><td>{e['dist']} m</td><td>{e['id']}</td><td>{e['cls']}</td><td>{e['type']}</td><td>{e['sev']}</td></tr>")
    p.append("</table><p style='color:#8899b3'>Generated by PipeSentinel AI — CNN detection/segmentation, "
             "ANN severity scoring, GRU track stabilization.</p></body></html>")
    return "".join(p)


def build_report_json(eng):
    finds = []
    for t in eng.findings():
        finds.append({
            "id": f"F-{t.tid:03d}", "class": CLASS_LABEL[t.cls],
            "severity": round(float(t.severity), 1), "grade": grade_of(t.severity),
            "confidence": round(float(t.conf), 2), "observations": t.obs,
            "reobservations": t.reobs, "first_m": round(float(t.first_dist), 2),
            "last_m": round(float(t.last_dist), 2), "status": t.state,
        })
    payload = dict(generated=datetime.now().isoformat(timespec="seconds"), source=eng.source,
                   frames=eng.frame_idx, distance_m=round(eng.distance(), 2),
                   findings=finds, events=eng.tracker.events[-200:], models=st.session_state.models["meta"])
    return json.dumps(payload, indent=2, default=_jd)


def build_events_csv(eng):
    df = pd.DataFrame(eng.tracker.events)
    return df.to_csv(index=False) if not df.empty else "frame,dist,id,class,type,sev\n"


# =====================================================================
# Streamlit UI
# =====================================================================
st.set_page_config(page_title="PipeSentinel AI — Pipeline Inspection", page_icon="🛰️", layout="wide")

st.markdown("""
<style>
.ps-chip{background:#141c2b;border:1px solid #2e3b52;padding:4px 12px;border-radius:999px;
         font-size:12.5px;color:#dbe4ff;display:inline-block;margin:0 6px 6px 0;font-weight:600}
.ps-title{font-size:26px;font-weight:800;color:#eaf1ff}
.ps-title span{color:#7fb2ff}
div[data-testid="stMetric"]{background:rgba(17,24,39,.65);border:1px solid #243044;border-radius:12px;padding:10px 12px}
</style>""", unsafe_allow_html=True)


def init_state():
    ss = st.session_state
    ss.setdefault("running", True)
    ss.setdefault("source", "auto")
    ss.setdefault("speed", 0.30)
    ss.setdefault("conf_thr", 0.45)
    ss.setdefault("seg_thr", 0.38)
    ss.setdefault("frames_per_tick", 2)
    ss.setdefault("refresh_ms", 160)
    ss.setdefault("show_mask", True)
    ss.setdefault("show_boxes", True)
    ss.setdefault("show_hud", True)
    ss.setdefault("stabilize", True)
    ss.setdefault("loop_video", True)
    ss.setdefault("do_step", False)
    ss.setdefault("notice", None)
    ss.setdefault("engine_key", None)
    ss.setdefault("video_path", None)
    ss.setdefault("upload_id", None)


def get_engine(models):
    ss = st.session_state
    key = (ss.source, ss.upload_id, ss.loop_video)
    if ss.get("engine_key") != key or ss.get("engine") is None:
        old = ss.get("engine")
        if old is not None:
            old.release()
        ss.notice = None
        src = ss.source
        try:
            if src == "auto":
                try:
                    eng = Engine(models, "webcam", speed=ss.speed)
                except Exception:
                    eng = Engine(models, "sample", speed=ss.speed)
                    ss.notice = ("📷 No usable camera detected — automatically playing the built-in sample "
                                 "inspection run (live CNN + ANN + GRU inference).")
            elif src == "webcam":
                try:
                    eng = Engine(models, "webcam", speed=ss.speed)
                except Exception as e:
                    eng = Engine(models, "sample", speed=ss.speed)
                    ss.notice = f"📷 Webcam unavailable ({e}) — switched to the built-in sample run."
            elif src == "upload":
                if ss.get("video_path"):
                    eng = Engine(models, "video", video_path=ss.video_path, speed=ss.speed, loop=ss.loop_video)
                else:
                    eng = Engine(models, "sample", speed=ss.speed)
                    ss.notice = "⬆️ No video uploaded yet — playing the built-in sample run meanwhile."
            else:
                eng = Engine(models, "sample", speed=ss.speed)
        except Exception as e:
            st.error(f"Engine error: {e}")
            st.stop()
        ss.engine = eng
        ss.engine_key = key
        ss.running = True
    eng = ss.engine
    eng.speed = ss.speed
    return eng


def render_live(models, eng):
    ss = st.session_state
    b1, b2, _ = st.columns([1, 1, 5])
    if b1.button("⏸ Pause" if ss.running else "▶ Resume", key="b_play", use_container_width=True):
        ss.running = not ss.running
    if b2.button("⏭ Step +1", key="b_step", use_container_width=True):
        ss.do_step = True

    n_steps = ss.frames_per_tick if ss.running else 0
    if ss.do_step:
        n_steps = max(1, n_steps)
        ss.do_step = False
    for _ in range(n_steps):
        eng.step(conf_thr=ss.conf_thr, seg_thr=ss.seg_thr, stabilize=ss.stabilize)

    finds = eng.findings()
    active = [t for t in finds if t.state != "closed"]
    crit = sum(1 for t in finds if t.severity >= 75)
    state_chip = "🔴 LIVE" if ss.running and not eng.ended else ("⏹ ENDED" if eng.ended else "⏸ PAUSED")
    src_name = {"sample": "Built-in sample run", "webcam": "Webcam", "video": "Uploaded video"}[eng.source]
    st.markdown(
        f'<span class="ps-chip">{state_chip}</span>'
        f'<span class="ps-chip">🎥 {src_name}</span>'
        f'<span class="ps-chip">📏 {eng.distance():.2f} m surveyed</span>'
        f'<span class="ps-chip">🖼 frame {eng.frame_idx}</span>'
        f'<span class="ps-chip">🧠 CNN→ANN→GRU on {models["meta"]["device"]}</span>',
        unsafe_allow_html=True)

    vis = annotate(eng, ss.show_mask, ss.show_boxes, ss.show_hud)
    if vis is not None:
        st.image(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB), use_container_width=True,
                 caption=f"Live inspection view — {src_name}")
    else:
        st.info("Starting stream…")

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Distance", f"{eng.distance():.2f} m")
    m2.metric("Findings", len(finds))
    m3.metric("Critical", crit)
    m4.metric("Active tracks", len(active))
    m5.metric("Detections (last)", len(eng.last_dets))
    m6.metric("AI throughput", f"{eng.fps_ema:.1f} fps")

    c1, c2 = st.columns(2)
    with c1:
        st.caption("🎯 Severity dashboard — findings vs distance")
        if finds:
            rows = [dict(id=f"F-{t.tid:03d}", **{"class": CLASS_LABEL[t.cls]}, severity=round(float(t.severity), 1),
                         first_m=round(float(t.first_dist), 2), obs=t.obs, reobs=t.reobs, status=t.state)
                    for t in finds]
            dff = pd.DataFrame(rows)
            fig = px.scatter(dff, x="first_m", y="severity", color="class", size="obs",
                             hover_data=["id", "status", "reobs"], color_discrete_map=CLASS_PLOTLY, height=250)
            for yv, g in [(75, "Critical"), (50, "Major"), (25, "Minor")]:
                fig.add_hline(y=yv, line_dash="dot", line_color=GRADE_HEX[g], opacity=0.6)
            fig.update_layout(template="plotly_dark", margin=dict(l=10, r=10, t=10, b=10),
                              legend=dict(orientation="h", y=-0.35), paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Collecting findings…")
    with c2:
        st.caption("📈 Live telemetry — active tracks & mean severity")
        if len(eng.history) > 2:
            dh = pd.DataFrame(eng.history)
            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(x=dh["d"], y=dh["active"], name="active tracks",
                                      line=dict(color="#3ec6ff", width=2)))
            fig2.add_trace(go.Scatter(x=dh["d"], y=dh["sev"], name="mean severity",
                                      yaxis="y2", line=dict(color="#ff8c1a", width=2)))
            fig2.update_layout(template="plotly_dark", height=250, margin=dict(l=10, r=10, t=10, b=10),
                               yaxis=dict(title="tracks"), yaxis2=dict(title="severity", overlaying="y",
                               side="right", range=[0, 100]), legend=dict(orientation="h", y=-0.35),
                               paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig2, use_container_width=True)
        else:
            st.info("Telemetry buffer filling…")

    with st.expander("📏 Defect timeline — observation spans along distance"):
        rows = [dict(id=f"F-{t.tid:03d}", **{"class": CLASS_LABEL[t.cls]},
                     start=float(t.first_dist), end=max(float(t.last_dist), float(t.first_dist) + 0.05))
                for t in finds]
        if rows:
            dft = pd.DataFrame(rows)
            figt = px.timeline(dft, x_start="start", x_end="end", y="id", color="class",
                               color_discrete_map=CLASS_PLOTLY, height=300)
            figt.update_yaxes(autorange="reversed")
            figt.update_layout(template="plotly_dark", margin=dict(l=10, r=10, t=10, b=10),
                               paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(figt, use_container_width=True)

    st.caption("🗂 Inspection findings (persistent track IDs)")
    if finds:
        rows = [dict(ID=f"F-{t.tid:03d}", Class=CLASS_LABEL[t.cls], Severity=round(float(t.severity), 1),
                     Grade=grade_of(t.severity), Status=t.state, Conf=round(float(t.conf), 2),
                     Obs=t.obs, Reobs=t.reobs, **{"First (m)": round(float(t.first_dist), 2),
                                                  "Last (m)": round(float(t.last_dist), 2)},
                     **{"GRU vis-next %": int(t.vis_p * 100)}) for t in sorted(finds, key=lambda z: -z.severity)]
        st.dataframe(pd.DataFrame(rows), height=240, use_container_width=True, hide_index=True)
    with st.expander("🧾 Event log (raised / re-observed / closed)"):
        if eng.tracker.events:
            for e in eng.tracker.events[-14:][::-1]:
                verb = {"new": "raised", "reobs": "re-observed ✅", "closed": "closed"}[e["type"]]
                st.text(f"[{e['dist']:7.2f} m]  {e['id']}  {e['cls']:<14} {verb:<16} sev {e['sev']}")
        else:
            st.text("No events yet.")

    if ss.get("_rep_frame") != eng.frame_idx // 12:
        ss._rep_frame = eng.frame_idx // 12
        ss._rep_html = build_report_html(eng)
        ss._rep_json = build_report_json(eng)
        ss._rep_csv = build_events_csv(eng)
    e1, e2, e3 = st.columns(3)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    e1.download_button("📄 Export HTML report", ss._rep_html, file_name=f"PipeSentinel_{ts}.html",
                       mime="text/html", use_container_width=True)
    e2.download_button("🧾 Export JSON", ss._rep_json, file_name=f"PipeSentinel_{ts}.json",
                       mime="application/json", use_container_width=True)
    e3.download_button("🗃 Export CSV (events)", ss._rep_csv, file_name=f"PipeSentinel_{ts}.csv",
                       mime="text/csv", use_container_width=True)


def main():
    init_state()
    st.markdown('<div class="ps-title">🛰️ PipeSentinel <span>AI</span></div>', unsafe_allow_html=True)
    st.caption("CNN defect detection • ANN severity scoring • GRU track stabilization • distance-mapped findings")

    with st.sidebar:
        st.markdown("### ⚙️ Control Room")
        st.selectbox("Video source", options=["auto", "sample", "webcam", "upload"], key="source",
                     format_func=lambda s: {"auto": "🤖 Auto (camera → sample)",
                                            "sample": "🎬 Built-in sample run",
                                            "webcam": "📷 Webcam",
                                            "upload": "⬆️ Upload video"}[s])
        if st.session_state.source == "upload":
            up = st.file_uploader("Inspection video", type=["mp4", "avi", "mov", "mkv", "webm"], key="uploader")
            if up is not None:
                uid = f"{up.name}_{up.size}"
                if st.session_state.get("upload_id") != uid:
                    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(up.name)[1] or ".mp4")
                    tmp.write(up.getvalue())
                    tmp.close()
                    st.session_state.video_path = tmp.name
                    st.session_state.upload_id = uid
        st.slider("Robot speed (m/s)", 0.05, 1.0, 0.30, 0.05, key="speed")
        st.slider("Detection confidence", 0.25, 0.90, 0.45, 0.05, key="conf_thr")
        st.slider("Segmentation threshold", 0.20, 0.80, 0.38, 0.05, key="seg_thr")
        st.slider("Playback speed (frames/tick)", 1, 6, 2, key="frames_per_tick")
        st.checkbox("GRU track stabilization", key="stabilize")
        st.checkbox("Overlay segmentation", key="show_mask")
        st.checkbox("Bounding boxes + labels", key="show_boxes")
        st.checkbox("Distance HUD", key="show_hud")
        st.checkbox("Loop uploaded video", key="loop_video")
        if st.button("♻️ Reset & restart inspection", use_container_width=True):
            st.session_state.pop("engine", None)
            st.session_state.pop("engine_key", None)
            st.session_state.running = True
            st.rerun()
        if "models" in st.session_state:
            with st.expander("🧠 Model zoo"):
                meta = st.session_state.models["meta"]
                st.markdown(f"**Device:** `{meta['device']}`")
                st.markdown(f"**CNN detector/segmenter:** {meta['cnn_params']:,} params · loss {meta['cnn_loss']}")
                st.markdown(f"**Severity ANN:** {meta['ann_params']:,} params · MSE {meta['ann_mse']}")
                st.markdown(f"**Track GRU:** {meta['gru_params']:,} params · loss {meta['gru_loss']}")
                st.caption("All three models are calibrated in-app at boot on procedurally generated labeled pipe imagery.")

    # ---- AI boot camp (runs once per process; widget updates happen OUTSIDE any cached function) ----
    if "models" not in st.session_state:
        boot_box = st.container()
        with boot_box:
            boot_msg = st.empty()
            boot_bar = st.progress(0.0)

        def _boot_cb(frac, msg=None):
            if msg is not None:
                boot_msg.markdown(f"**🧠 AI boot camp:** {msg}")
            boot_bar.progress(min(1.0, float(frac)))

        already_warm = "models" in _MODEL_STORE
        if already_warm:
            boot_msg.markdown("**🧠 AI boot camp:** loading calibrated models…")
        try:
            st.session_state.models = get_models(_boot_cb)
        except Exception as e:
            boot_box.empty()
            st.error(f"Model boot failed: {e}")
            st.stop()
        boot_box.empty()
    models = st.session_state.models

    eng = get_engine(models)
    if st.session_state.notice:
        st.info(st.session_state.notice)
    if eng.ended:
        st.warning("Video finished — press **Reset & restart inspection** in the sidebar, or enable looping.")

    if hasattr(st, "fragment"):
        @st.fragment(run_every=timedelta(milliseconds=int(st.session_state.refresh_ms)))
        def live_view():
            render_live(models, eng)
        live_view()
    else:  # graceful fallback for older Streamlit versions
        render_live(models, eng)
        if st.session_state.running and not eng.ended:
            time.sleep(st.session_state.refresh_ms / 1000.0)
            try:
                st.rerun()
            except Exception:
                pass

    st.caption("PipeSentinel AI demo — frame→distance mapping via robot speed; findings persist with track IDs, "
               "re-observation boosts severity confidence; export HTML/JSON/CSV reports from the live panel.")


main()