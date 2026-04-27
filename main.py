"""Dr. Strange AI webcam — draw a loop, open your palm in it, get a shield.

MAGIC mode flow:
    1. Point your index finger and move it in a closed loop (circle /
       polygon). A fiery ring locks where you drew.
    2. Open your palm inside that ring. A spinning Dr. Strange shield
       appears on your palm.
    3. The shield follows your palm and stays on until you close the
       hand into a fist.

Controls:
    q / Esc   quit
    m         toggle mirror (selfie) view
    h         toggle hand landmark debug overlay
    c         clear pen canvas + turn off any active shields / portals
    1 / 2 / 3 pen / eraser / magic
    +         bigger visuals
    -         smaller
"""

import math
import os
import ssl
import subprocess
import time
from collections import deque

import cv2
import numpy as np

import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

from portal import build_portal_ring, render_arc_ring
from shield import build_shield


# --- Config ---------------------------------------------------------------
CAM_INDEX = 0
CAM_WIDTH = 960
CAM_HEIGHT = 540

RING_BASE_SIZE = 512
RING_SPIN_DEG_PER_SEC = 60.0
SHIELD_SCALE = 3.0
SHIELD_PORTAL_INSIDE = 0.45   # fraction of ring radius counted as "inside"

MAX_HANDS = 2

# --- Circle-drawing detection tuning --------------------------------------
TRAIL_WINDOW_S = 2.2
MIN_TRAIL_POINTS = 3
MIN_RADIUS_PX = 18.0
MIN_SPEED_PX_S = 20.0
MIN_ANGLE_STEP_RAD = 0.005
ACCUM_DECAY = 0.92
STOP_COMMIT_PROGRESS = 0.25
STOP_COMMIT_TIME = 0.30
LOOP_MIN_POINTS = 12
LOOP_MIN_SPAN_PX = 60.0
LOOP_PATH_SPAN_RATIO = 2.2
LOOP_CLOSE_FRAC = 0.35

# --- Locked portal (fire ring) --------------------------------------------
PORTAL_LIFE_S = 6.0         # how long a drawn ring stays usable
PORTAL_FADE_OUT_S = 1.0     # final fade-out tail
PORTAL_RADIUS_MULT = 3.0    # rendered ring size = trail radius × this

# --- Fire trail (finger tracer) -------------------------------------------
FIRE_TRAIL_AGE_S = 1.5
FIRE_TRAIL_MAX_THICK = 8

# --- Virtual buttons / pen / eraser ---------------------------------------
BUTTON_DWELL_S = 0.5
PEN_COLOR_BGR = (0, 255, 255)
PEN_THICKNESS = 5
ERASER_RADIUS = 28
MAX_TIP_JUMP_PX = 220
DEFAULT_MODE = "magic"

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "hand_landmarker.task")


# --- Model download -------------------------------------------------------
def ensure_model() -> str:
    if os.path.exists(MODEL_PATH) and os.path.getsize(MODEL_PATH) > 0:
        return MODEL_PATH
    print(f"Downloading hand_landmarker.task to {MODEL_PATH} ...")
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    try:
        import urllib.request
        with urllib.request.urlopen(MODEL_URL, context=ctx, timeout=60) as r, \
                open(MODEL_PATH, "wb") as f:
            f.write(r.read())
    except Exception as e:
        print(f"  urllib failed ({e}); trying curl --insecure ...")
        try:
            subprocess.run(
                ["curl.exe", "-kfL", "--retry", "3", "-o", MODEL_PATH, MODEL_URL],
                check=True,
            )
        except Exception as e2:
            if os.path.exists(MODEL_PATH):
                try:
                    os.remove(MODEL_PATH)
                except OSError:
                    pass
            raise SystemExit(f"Could not download model: {e2}")
    print("Download complete.")
    return MODEL_PATH


# --- Overlay helpers ------------------------------------------------------
def overlay_bgra(bg_bgr: np.ndarray, fg_bgra: np.ndarray, cx: int, cy: int) -> None:
    H, W = bg_bgr.shape[:2]
    fh, fw = fg_bgra.shape[:2]
    x0, y0 = cx - fw // 2, cy - fh // 2
    x1, y1 = x0 + fw, y0 + fh
    bx0, by0 = max(0, x0), max(0, y0)
    bx1, by1 = min(W, x1), min(H, y1)
    if bx0 >= bx1 or by0 >= by1:
        return
    fx0, fy0 = bx0 - x0, by0 - y0
    fx1, fy1 = fx0 + (bx1 - bx0), fy0 + (by1 - by0)
    fg_roi = fg_bgra[fy0:fy1, fx0:fx1]
    bg_roi = bg_bgr[by0:by1, bx0:bx1]
    alpha = fg_roi[..., 3:4].astype(np.float32) / 255.0
    fg_rgb = fg_roi[..., :3].astype(np.float32)
    bg_roi[:] = (fg_rgb * alpha + bg_roi.astype(np.float32) * (1 - alpha)).astype(np.uint8)


def apply_alpha_fade(bgra: np.ndarray, fade: float) -> None:
    if fade >= 1.0:
        return
    bgra[..., 3] = (bgra[..., 3].astype(np.float32) * max(0.0, fade)).astype(np.uint8)


def rotate_and_scale(bgra: np.ndarray, size: int, angle_deg: float) -> np.ndarray:
    size = max(16, int(size))
    scaled = cv2.resize(bgra, (size, size), interpolation=cv2.INTER_LINEAR)
    M = cv2.getRotationMatrix2D((size / 2, size / 2), angle_deg, 1.0)
    return cv2.warpAffine(
        scaled, M, (size, size), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0),
    )


# --- Hand geometry --------------------------------------------------------
WRIST, INDEX_MCP, MIDDLE_MCP, PINKY_MCP = 0, 5, 9, 17

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
]

INDEX_TIP, INDEX_PIP_LM = 8, 6


def index_tip_px(landmarks, w: int, h: int) -> tuple[float, float]:
    lm = landmarks[INDEX_TIP]
    return float(lm.x * w), float(lm.y * h)


def is_index_extended(landmarks) -> bool:
    def d(a: int, b: int) -> float:
        return math.hypot(landmarks[a].x - landmarks[b].x,
                          landmarks[a].y - landmarks[b].y)
    return d(INDEX_TIP, WRIST) > d(INDEX_PIP_LM, WRIST) * 1.05


def is_open_palm(landmarks) -> bool:
    """All four non-thumb fingers extended — a flat open palm."""
    def d(a: int, b: int) -> float:
        return math.hypot(landmarks[a].x - landmarks[b].x,
                          landmarks[a].y - landmarks[b].y)
    fingers = [(5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)]
    extended = sum(1 for mcp, pip, tip in fingers
                   if d(mcp, tip) > d(mcp, pip) * 1.7)
    return extended >= 4


def is_fist(landmarks) -> bool:
    """Non-thumb fingers curled back toward the palm — a closed fist."""
    def d(a: int, b: int) -> float:
        return math.hypot(landmarks[a].x - landmarks[b].x,
                          landmarks[a].y - landmarks[b].y)
    fingers = [(5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)]
    curled = sum(1 for mcp, pip, tip in fingers
                 if d(mcp, tip) < d(mcp, pip) * 1.2)
    return curled >= 3


def palm_center_and_span(landmarks, w: int, h: int) -> tuple[float, float, float]:
    idxs = [WRIST, INDEX_MCP, MIDDLE_MCP, PINKY_MCP]
    xs = [landmarks[i].x * w for i in idxs]
    ys = [landmarks[i].y * h for i in idxs]
    cx = sum(xs) / len(xs)
    cy = sum(ys) / len(ys)
    width = math.hypot(landmarks[INDEX_MCP].x * w - landmarks[PINKY_MCP].x * w,
                       landmarks[INDEX_MCP].y * h - landmarks[PINKY_MCP].y * h)
    length = math.hypot(landmarks[WRIST].x * w - landmarks[MIDDLE_MCP].x * w,
                        landmarks[WRIST].y * h - landmarks[MIDDLE_MCP].y * h)
    span = 0.5 * (width + length)
    return cx, cy, span


def draw_landmarks(frame: np.ndarray, landmarks, w: int, h: int) -> None:
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (0, 255, 0), 1, cv2.LINE_AA)
    for p in pts:
        cv2.circle(frame, p, 3, (0, 0, 255), -1, cv2.LINE_AA)


# --- Pen / eraser canvas helpers ------------------------------------------
def pen_stroke(canvas: np.ndarray, p1: tuple[int, int], p2: tuple[int, int],
               color_bgr: tuple[int, int, int], thick: int) -> None:
    b, g, r = color_bgr
    cv2.line(canvas, p1, p2, (b, g, r, 255), thick, cv2.LINE_AA)


def eraser_stroke(canvas: np.ndarray, p1: tuple[int, int], p2: tuple[int, int],
                  radius: int) -> None:
    h, w = canvas.shape[:2]
    x1, y1 = p1
    x2, y2 = p2
    dist = max(1, int(math.hypot(x2 - x1, y2 - y1)))
    steps = max(1, dist // max(1, radius // 2))
    for s in range(steps + 1):
        t = s / steps
        cx = int(x1 + (x2 - x1) * t)
        cy = int(y1 + (y2 - y1) * t)
        x0, y0 = max(0, cx - radius), max(0, cy - radius)
        x1_, y1_ = min(w, cx + radius + 1), min(h, cy + radius + 1)
        if x0 >= x1_ or y0 >= y1_:
            continue
        roi = canvas[y0:y1_, x0:x1_]
        yy, xx = np.ogrid[:y1_ - y0, :x1_ - x0]
        mask = (xx - (cx - x0)) ** 2 + (yy - (cy - y0)) ** 2 <= radius ** 2
        roi[mask] = 0


def composite_canvas_onto_frame(frame: np.ndarray, canvas: np.ndarray) -> None:
    alpha = canvas[..., 3:4].astype(np.float32) / 255.0
    rgb = canvas[..., :3].astype(np.float32)
    frame[:] = (rgb * alpha + frame.astype(np.float32) * (1 - alpha)).astype(np.uint8)


# --- Virtual buttons ------------------------------------------------------
BUTTON_DEFS = [
    ("pen",    "PEN",    (200, 220, 100)),
    ("eraser", "ERASER", (140, 140, 240)),
    ("magic",  "MAGIC",  ( 60, 180, 255)),
    ("clear",  "CLEAR",  ( 80,  80, 220)),
]
ACTION_BUTTONS = {"clear"}


def make_buttons(frame_w: int, frame_h: int) -> list[dict]:
    n = len(BUTTON_DEFS)
    bw, bh = 128, 56
    gap = 14
    total_w = n * bw + (n - 1) * gap
    x0 = (frame_w - total_w) // 2
    y0 = 14
    buttons = []
    for idx, (bid, label, colour) in enumerate(BUTTON_DEFS):
        buttons.append({
            "id": bid, "label": label, "colour": colour,
            "x": x0 + idx * (bw + gap), "y": y0, "w": bw, "h": bh,
        })
    return buttons


def button_at(pt: tuple[float, float], buttons: list[dict]) -> str | None:
    x, y = pt
    for b in buttons:
        if b["x"] <= x <= b["x"] + b["w"] and b["y"] <= y <= b["y"] + b["h"]:
            return b["id"]
    return None


def draw_buttons(frame: np.ndarray, buttons: list[dict], mode: str,
                 dwell_id: str | None, dwell_progress: float) -> None:
    for b in buttons:
        x, y, bw, bh = b["x"], b["y"], b["w"], b["h"]
        active = (mode == b["id"])
        bg = b["colour"] if active else (55, 55, 55)
        overlay = frame.copy()
        cv2.rectangle(overlay, (x, y), (x + bw, y + bh), bg, -1)
        cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, dst=frame)
        border_col = (255, 255, 255) if active else (180, 180, 180)
        cv2.rectangle(frame, (x, y), (x + bw, y + bh), border_col, 2, cv2.LINE_AA)
        (tw, th), _ = cv2.getTextSize(b["label"], cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        tx = x + (bw - tw) // 2
        ty = y + (bh + th) // 2 - 2
        cv2.putText(frame, b["label"], (tx, ty), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (255, 255, 255), 2, cv2.LINE_AA)
        if dwell_id == b["id"] and dwell_progress > 0:
            bar = int(bw * min(1.0, dwell_progress))
            cv2.rectangle(frame, (x, y + bh - 5), (x + bar, y + bh - 1),
                          (0, 255, 255), -1)


# --- Fire trail renderer --------------------------------------------------
def render_fire_trail(frame: np.ndarray, trail, now: float) -> None:
    """Additively draw a glowing orange trail along the recent finger path.

    Only allocates a small bounding-box layer around the trail rather than
    a full-frame buffer, so bloom blur stays cheap.
    """
    if len(trail) < 2:
        return
    pts = [p for p in trail if now - p[2] < FIRE_TRAIL_AGE_S]
    if len(pts) < 2:
        return
    H, W = frame.shape[:2]
    pad = FIRE_TRAIL_MAX_THICK + 8
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x0 = max(0, int(min(xs)) - pad)
    y0 = max(0, int(min(ys)) - pad)
    x1 = min(W, int(max(xs)) + pad)
    y1 = min(H, int(max(ys)) + pad)
    if x1 <= x0 or y1 <= y0:
        return
    layer = np.zeros((y1 - y0, x1 - x0, 3), dtype=np.uint8)
    for i in range(1, len(pts)):
        ax, ay, _t1 = pts[i - 1]
        bx, by, t2 = pts[i]
        age = now - t2
        k = max(0.0, 1.0 - age / FIRE_TRAIL_AGE_S)
        thick = max(1, int(FIRE_TRAIL_MAX_THICK * k))
        color = (int(30 * k), int(170 * k), int(255 * k))
        cv2.line(layer,
                 (int(ax - x0), int(ay - y0)),
                 (int(bx - x0), int(by - y0)),
                 color, thick, cv2.LINE_AA)
    bloom = cv2.GaussianBlur(layer, (0, 0), 4)
    roi = frame[y0:y1, x0:x1]
    cv2.add(roi, layer, dst=roi)
    cv2.add(roi, bloom, dst=roi)


# --- Circle-draw tracker --------------------------------------------------
def _wrap_pi(a: float) -> float:
    while a > math.pi:
        a -= 2 * math.pi
    while a < -math.pi:
        a += 2 * math.pi
    return a


class HandTracker:
    """Tracks one hand's index-finger trail and detects closed loops."""

    def __init__(self) -> None:
        self.trail: deque[tuple[float, float, float]] = deque()
        self.fire_trail: deque[tuple[float, float, float]] = deque()
        self.accum_angle: float = 0.0
        self.last_theta: float | None = None
        self.start_angle_deg: float = 0.0
        self.centre: tuple[float, float] = (0.0, 0.0)
        self.radius: float = 0.0
        self.last_fast_t: float = 0.0

    def update(self, px: float, py: float, t: float) -> tuple[float, bool]:
        self.trail.append((px, py, t))
        self.fire_trail.append((px, py, t))
        while self.trail and self.trail[0][2] < t - TRAIL_WINDOW_S:
            self.trail.popleft()
        while self.fire_trail and self.fire_trail[0][2] < t - FIRE_TRAIL_AGE_S:
            self.fire_trail.popleft()

        if len(self.trail) < MIN_TRAIL_POINTS:
            return 0.0, False

        xs = [p[0] for p in self.trail]
        ys = [p[1] for p in self.trail]
        c = (sum(xs) / len(xs), sum(ys) / len(ys))

        t0 = self.trail[0][2]
        tN = self.trail[-1][2]
        if tN > t0:
            dx = self.trail[-1][0] - self.trail[0][0]
            dy = self.trail[-1][1] - self.trail[0][1]
            speed = math.hypot(dx, dy) / (tN - t0)
        else:
            speed = 0.0

        dx = px - c[0]
        dy = py - c[1]
        r = math.hypot(dx, dy)

        moving_fast = speed >= MIN_SPEED_PX_S and r >= MIN_RADIUS_PX
        if moving_fast:
            self.last_fast_t = t
            theta = math.atan2(dy, dx)
            if self.last_theta is None or abs(self.accum_angle) < 1e-6:
                self.last_theta = theta
                self.accum_angle = 0.0
                self.start_angle_deg = math.degrees(theta)
                self.centre = c
                self.radius = r
            else:
                dth = _wrap_pi(theta - self.last_theta)
                if abs(dth) >= MIN_ANGLE_STEP_RAD:
                    self.accum_angle += dth
                self.last_theta = theta
                a = 0.15
                self.centre = (
                    self.centre[0] * (1 - a) + c[0] * a,
                    self.centre[1] * (1 - a) + c[1] * a,
                )
                self.radius = self.radius * (1 - a) + r * a
        else:
            self.accum_angle *= ACCUM_DECAY
            if abs(self.accum_angle) < 0.02:
                self.accum_angle = 0.0
                self.last_theta = None

        progress = min(1.0, abs(self.accum_angle) / (2 * math.pi))

        # Geometric loop closure — catch polygonal / wobbly loops that the
        # signed-angle path misses.
        if len(self.trail) >= LOOP_MIN_POINTS:
            span = max(max(xs) - min(xs), max(ys) - min(ys))
            if span >= LOOP_MIN_SPAN_PX:
                path_len = 0.0
                for i in range(1, len(self.trail)):
                    path_len += math.hypot(
                        self.trail[i][0] - self.trail[i - 1][0],
                        self.trail[i][1] - self.trail[i - 1][1],
                    )
                start_dist = math.hypot(px - self.trail[0][0],
                                         py - self.trail[0][1])
                if (path_len >= LOOP_PATH_SPAN_RATIO * span
                        and start_dist <= LOOP_CLOSE_FRAC * span):
                    self.centre = (sum(xs) / len(xs), sum(ys) / len(ys))
                    self.radius = span / 2.0
                    return 1.0, moving_fast

        return progress, moving_fast

    def reset(self) -> None:
        self.accum_angle = 0.0
        self.last_theta = None
        self.trail.clear()
        # fire_trail intentionally NOT cleared so it fades naturally


# --- Main loop ------------------------------------------------------------
def main() -> None:
    model_path = ensure_model()
    print("Building textures ...")
    ring_tex = build_portal_ring(RING_BASE_SIZE)
    shield_tex = build_shield(RING_BASE_SIZE)
    print("Ready.")

    # Per-hand state
    shields_on: dict[int, bool] = {}        # True -> shield is active on that hand
    trackers: dict[int, HandTracker] = {}   # circle-draw tracker per hand slot
    last_tips: dict[int, tuple[float, float]] = {}
    # Each entry: {cx, cy, r, created_at}
    locked_portals: list[dict] = []
    orphan_fire_trails: list[deque] = []

    draw_canvas: np.ndarray | None = None

    mode = DEFAULT_MODE
    dwell_button: str | None = None
    dwell_start: float = 0.0
    dwell_after_click: bool = False

    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=MAX_HANDS,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    landmarker = vision.HandLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)
    if not cap.isOpened():
        raise SystemExit(f"Could not open webcam at index {CAM_INDEX}")

    mirror = True
    show_landmarks = False
    scale_mult = 1.0

    t_start = time.time()
    fps_t = t_start
    fps_n = 0
    fps = 0.0

    win = "Dr. Strange Webcam - q to quit"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    def commit_portal(tr: HandTracker) -> None:
        locked_portals.append({
            "cx": float(tr.centre[0]),
            "cy": float(tr.centre[1]),
            "r": float(tr.radius),
            "created_at": time.time(),
        })
        tr.reset()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue
            if mirror:
                frame = cv2.flip(frame, 1)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            now = time.time()
            ts_ms = int((now - t_start) * 1000)
            result = landmarker.detect_for_video(mp_image, ts_ms)

            h, w = frame.shape[:2]
            ring_spin = ((now - t_start) * RING_SPIN_DEG_PER_SEC) % 360.0

            if draw_canvas is None or draw_canvas.shape[:2] != (h, w):
                draw_canvas = np.zeros((h, w, 4), dtype=np.uint8)
            buttons = make_buttons(w, h)

            # ---- First pass: which button (if any) is being dwelled? ----
            over_btn: str | None = None
            if result.hand_landmarks:
                for hand_lms in result.hand_landmarks:
                    if not is_index_extended(hand_lms):
                        continue
                    tx, ty = index_tip_px(hand_lms, w, h)
                    hit = button_at((tx, ty), buttons)
                    if hit is not None:
                        over_btn = hit
                        break

            if over_btn is None:
                dwell_button = None
                dwell_after_click = False
                dwell_progress = 0.0
            else:
                if dwell_button != over_btn:
                    dwell_button = over_btn
                    dwell_start = now
                    dwell_after_click = False
                dwell_progress = min(1.0, (now - dwell_start) / BUTTON_DWELL_S)
                if dwell_progress >= 1.0 and not dwell_after_click:
                    dwell_after_click = True
                    if over_btn in ACTION_BUTTONS:
                        if over_btn == "clear":
                            if draw_canvas is not None:
                                draw_canvas[:] = 0
                            shields_on.clear()
                            locked_portals.clear()
                            orphan_fire_trails.clear()
                            for tr in trackers.values():
                                tr.reset()
                    else:
                        mode = over_btn
                        last_tips.clear()
                        if mode != "magic":
                            shields_on.clear()
                            for tr in trackers.values():
                                tr.reset()

            # ---- Second pass: per-hand behaviour ----
            seen: set[int] = set()
            if result.hand_landmarks:
                for i, hand_lms in enumerate(result.hand_landmarks):
                    seen.add(i)
                    tx, ty = index_tip_px(hand_lms, w, h)
                    extended = is_index_extended(hand_lms)
                    tip_over_btn = extended and (button_at((tx, ty), buttons) is not None)

                    cursor_col = {
                        "pen":    (0, 255, 255),
                        "eraser": (180, 180, 180),
                        "magic":  (0, 180, 255),
                    }.get(mode, (200, 200, 200))

                    if mode == "magic" and not tip_over_btn:
                        shield_active = shields_on.get(i, False)

                        if shield_active:
                            # Shield is already ON — only watch for fist
                            if is_fist(hand_lms):
                                shields_on[i] = False
                            # If a tracker is lingering, drop its active trail
                            if i in trackers:
                                tr = trackers[i]
                                if tr.fire_trail:
                                    orphan_fire_trails.append(tr.fire_trail)
                                del trackers[i]

                        elif is_open_palm(hand_lms):
                            # Palm is open — check if it's inside a portal
                            pcx, pcy, _ = palm_center_and_span(hand_lms, w, h)
                            for p in locked_portals:
                                psize = p["r"] * PORTAL_RADIUS_MULT * scale_mult
                                inside_r = psize * SHIELD_PORTAL_INSIDE
                                ddx = pcx - p["cx"]
                                ddy = pcy - p["cy"]
                                if ddx * ddx + ddy * ddy < inside_r * inside_r:
                                    shields_on[i] = True
                                    break
                            # Open palm is not a drawing gesture — drop tracker
                            if i in trackers:
                                tr = trackers[i]
                                if tr.fire_trail:
                                    orphan_fire_trails.append(tr.fire_trail)
                                del trackers[i]

                        else:
                            # Drawing mode: extend the finger trail
                            tr = trackers.setdefault(i, HandTracker())
                            progress, moving = tr.update(tx, ty, now)
                            render_fire_trail(frame, tr.fire_trail, now)

                            if (not moving
                                    and progress >= STOP_COMMIT_PROGRESS
                                    and (now - tr.last_fast_t) >= STOP_COMMIT_TIME):
                                commit_portal(tr)
                                progress = 0.0
                            if progress >= 0.999:
                                commit_portal(tr)
                                progress = 0.0

                            if progress > 0.005 and tr.radius >= MIN_RADIUS_PX:
                                arc_size = int(max(80, tr.radius * PORTAL_RADIUS_MULT * scale_mult))
                                sweep_deg = math.degrees(abs(tr.accum_angle))
                                if tr.accum_angle >= 0:
                                    start_deg = tr.start_angle_deg
                                else:
                                    start_deg = tr.start_angle_deg - sweep_deg
                                arc = render_arc_ring(
                                    ring_tex, arc_size,
                                    ring_angle=ring_spin,
                                    start_deg=start_deg, sweep_deg=sweep_deg,
                                )
                                apply_alpha_fade(arc, 0.45 + 0.55 * progress)
                                overlay_bgra(frame, arc,
                                             int(tr.centre[0]), int(tr.centre[1]))

                    elif mode == "pen" and extended and not tip_over_btn:
                        prev = last_tips.get(i)
                        if prev is not None:
                            ddx, ddy = tx - prev[0], ty - prev[1]
                            if ddx * ddx + ddy * ddy < MAX_TIP_JUMP_PX ** 2:
                                pen_stroke(
                                    draw_canvas,
                                    (int(prev[0]), int(prev[1])),
                                    (int(tx), int(ty)),
                                    PEN_COLOR_BGR, PEN_THICKNESS,
                                )
                        last_tips[i] = (tx, ty)

                    elif mode == "eraser" and extended and not tip_over_btn:
                        prev = last_tips.get(i)
                        if prev is not None:
                            ddx, ddy = tx - prev[0], ty - prev[1]
                            if ddx * ddx + ddy * ddy < MAX_TIP_JUMP_PX ** 2:
                                eraser_stroke(
                                    draw_canvas,
                                    (int(prev[0]), int(prev[1])),
                                    (int(tx), int(ty)),
                                    ERASER_RADIUS,
                                )
                            else:
                                eraser_stroke(
                                    draw_canvas,
                                    (int(tx), int(ty)),
                                    (int(tx), int(ty)),
                                    ERASER_RADIUS,
                                )
                        else:
                            eraser_stroke(
                                draw_canvas,
                                (int(tx), int(ty)),
                                (int(tx), int(ty)),
                                ERASER_RADIUS,
                            )
                        last_tips[i] = (tx, ty)
                        cv2.circle(frame, (int(tx), int(ty)), ERASER_RADIUS,
                                   (200, 200, 200), 1, cv2.LINE_AA)

                    else:
                        last_tips.pop(i, None)

                    cv2.circle(frame, (int(tx), int(ty)), 10, cursor_col, 2, cv2.LINE_AA)
                    cv2.circle(frame, (int(tx), int(ty)), 3, cursor_col, -1, cv2.LINE_AA)

                    if show_landmarks:
                        draw_landmarks(frame, hand_lms, w, h)

            # Drop state for hand slots no longer detected. Commit trackers
            # with a decent arc before dropping; orphan their fire trails.
            for k in list(trackers):
                if k not in seen:
                    tr = trackers[k]
                    prog = min(1.0, abs(tr.accum_angle) / (2 * math.pi))
                    if prog >= STOP_COMMIT_PROGRESS and tr.radius > MIN_RADIUS_PX:
                        commit_portal(tr)
                    if tr.fire_trail:
                        orphan_fire_trails.append(tr.fire_trail)
                    del trackers[k]
            for k in list(last_tips):
                if k not in seen:
                    del last_tips[k]
            for k in list(shields_on):
                if k not in seen:
                    del shields_on[k]

            # ---- Render orphan fire trails, aging them out ----
            still_orphans: list[deque] = []
            for ft in orphan_fire_trails:
                while ft and ft[0][2] < now - FIRE_TRAIL_AGE_S:
                    ft.popleft()
                if ft:
                    render_fire_trail(frame, ft, now)
                    still_orphans.append(ft)
            orphan_fire_trails = still_orphans

            # ---- Render locked portals as fire rings, fade out near EOL ----
            still_alive: list[dict] = []
            for p in locked_portals:
                age = now - p["created_at"]
                if age >= PORTAL_LIFE_S:
                    continue
                remaining = PORTAL_LIFE_S - age
                overall_alpha = min(1.0, remaining / PORTAL_FADE_OUT_S) \
                    if remaining < PORTAL_FADE_OUT_S else 1.0
                psize = int(p["r"] * PORTAL_RADIUS_MULT * scale_mult)
                ring = render_arc_ring(
                    ring_tex, psize,
                    ring_angle=ring_spin,
                    start_deg=0.0, sweep_deg=360.0,
                )
                apply_alpha_fade(ring, overall_alpha)
                overlay_bgra(frame, ring, int(p["cx"]), int(p["cy"]))
                still_alive.append(p)
            locked_portals = still_alive

            # ---- Render shield on any palm whose shield is currently ON ----
            if mode == "magic" and result.hand_landmarks:
                for i, hand_lms in enumerate(result.hand_landmarks):
                    if not shields_on.get(i, False):
                        continue
                    pcx, pcy, span = palm_center_and_span(hand_lms, w, h)
                    sh_size = max(80, int(span * SHIELD_SCALE * scale_mult))
                    shield = rotate_and_scale(shield_tex, sh_size, ring_spin)
                    overlay_bgra(frame, shield, int(pcx), int(pcy))

            # ---- Composite persistent pen canvas onto frame ----
            if draw_canvas is not None and draw_canvas.any():
                composite_canvas_onto_frame(frame, draw_canvas)

            # ---- Buttons on top of everything ----
            draw_buttons(frame, buttons, mode, dwell_button, dwell_progress)

            # ---- HUD ----
            fps_n += 1
            if now - fps_t >= 0.5:
                fps = fps_n / (now - fps_t)
                fps_t = now
                fps_n = 0

            active_shields = sum(1 for v in shields_on.values() if v)
            cv2.putText(frame,
                        f"{fps:4.1f} FPS  mode:{mode.upper()}  "
                        f"rings:{len(locked_portals)}  shields:{active_shields}",
                        (12, h - 42), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(frame,
                        "MAGIC: draw loop with finger, open palm inside ring, "
                        "fist to dismiss.  q m h c 1/2/3 +/-",
                        (12, h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (200, 200, 200), 1, cv2.LINE_AA)

            cv2.imshow(win, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                break
            elif key == ord('m'):
                mirror = not mirror
            elif key == ord('h'):
                show_landmarks = not show_landmarks
            elif key == ord('c'):
                shields_on.clear()
                locked_portals.clear()
                orphan_fire_trails.clear()
                for tr in trackers.values():
                    tr.reset()
                if draw_canvas is not None:
                    draw_canvas[:] = 0
            elif key == ord('1'):
                mode = "pen"
                last_tips.clear()
                shields_on.clear()
            elif key == ord('2'):
                mode = "eraser"
                last_tips.clear()
                shields_on.clear()
            elif key == ord('3'):
                mode = "magic"
                last_tips.clear()
            elif key in (ord('+'), ord('=')):
                scale_mult = min(3.0, scale_mult + 0.1)
            elif key in (ord('-'), ord('_')):
                scale_mult = max(0.3, scale_mult - 0.1)
    finally:
        cap.release()
        landmarker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
