"""Procedurally generate a Dr. Strange style mystic shield as a BGRA image.

The shield is drawn once at high resolution and cached. At runtime it is
scaled and rotated per hand per frame.
"""

import math
import numpy as np
import cv2


def _add_glow(img_bgra: np.ndarray, blur_ksize: int = 31, intensity: float = 0.6) -> np.ndarray:
    """Add an outer glow by blurring a copy of the alpha channel and compositing."""
    b, g, r, a = cv2.split(img_bgra)
    blurred_alpha = cv2.GaussianBlur(a, (blur_ksize, blur_ksize), 0)
    glow = np.zeros_like(img_bgra)
    # Warm gold/orange glow
    glow[..., 0] = 40   # B
    glow[..., 1] = 140  # G
    glow[..., 2] = 255  # R
    glow[..., 3] = (blurred_alpha.astype(np.float32) * intensity).clip(0, 255).astype(np.uint8)

    # Composite original over glow
    out = glow.copy()
    alpha_fg = a.astype(np.float32) / 255.0
    for c in range(3):
        out[..., c] = (img_bgra[..., c].astype(np.float32) * alpha_fg +
                       out[..., c].astype(np.float32) * (1 - alpha_fg)).astype(np.uint8)
    out[..., 3] = np.maximum(a, out[..., 3])
    return out


def build_shield(size: int = 512) -> np.ndarray:
    """Build the mystic shield as a BGRA image of shape (size, size, 4)."""
    img = np.zeros((size, size, 4), dtype=np.uint8)
    cx, cy = size // 2, size // 2
    R = size // 2 - 10

    gold = (60, 190, 255, 255)   # BGRA — warm gold
    bright = (120, 230, 255, 255)
    dim = (30, 120, 220, 255)

    # --- Outer rings ---
    cv2.circle(img, (cx, cy), R, gold, 3, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), int(R * 0.95), dim, 1, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), int(R * 0.88), gold, 2, cv2.LINE_AA)

    # Tick marks around outer ring
    n_ticks = 60
    for i in range(n_ticks):
        theta = 2 * math.pi * i / n_ticks
        r1 = int(R * 0.88)
        r2 = int(R * 0.95) if i % 5 else int(R * 0.97)
        p1 = (int(cx + r1 * math.cos(theta)), int(cy + r1 * math.sin(theta)))
        p2 = (int(cx + r2 * math.cos(theta)), int(cy + r2 * math.sin(theta)))
        cv2.line(img, p1, p2, gold, 1, cv2.LINE_AA)

    # --- Rune ring: small circles with symbols ---
    rune_R = int(R * 0.78)
    n_runes = 12
    for i in range(n_runes):
        theta = 2 * math.pi * i / n_runes
        px = int(cx + rune_R * math.cos(theta))
        py = int(cy + rune_R * math.sin(theta))
        cv2.circle(img, (px, py), 14, gold, 2, cv2.LINE_AA)
        # Tiny cross/star inside each rune
        cv2.line(img, (px - 6, py), (px + 6, py), bright, 1, cv2.LINE_AA)
        cv2.line(img, (px, py - 6), (px, py + 6), bright, 1, cv2.LINE_AA)

    # Ring connecting the runes
    cv2.circle(img, (cx, cy), rune_R, dim, 1, cv2.LINE_AA)

    # --- Middle ring ---
    mid_R = int(R * 0.60)
    cv2.circle(img, (cx, cy), mid_R, gold, 2, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), mid_R - 8, dim, 1, cv2.LINE_AA)

    # --- Inner geometric star (two overlapping triangles / hexagram-ish) ---
    inner_R = int(R * 0.50)
    pts_up = []
    pts_dn = []
    for i in range(3):
        a1 = -math.pi / 2 + 2 * math.pi * i / 3
        a2 = math.pi / 2 + 2 * math.pi * i / 3
        pts_up.append((int(cx + inner_R * math.cos(a1)), int(cy + inner_R * math.sin(a1))))
        pts_dn.append((int(cx + inner_R * math.cos(a2)), int(cy + inner_R * math.sin(a2))))
    cv2.polylines(img, [np.array(pts_up, np.int32)], True, gold, 2, cv2.LINE_AA)
    cv2.polylines(img, [np.array(pts_dn, np.int32)], True, gold, 2, cv2.LINE_AA)

    # --- Inner-inner ring & small details ---
    cv2.circle(img, (cx, cy), int(R * 0.28), gold, 2, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), int(R * 0.22), dim, 1, cv2.LINE_AA)

    # Spokes radiating out from center, inside the inner ring
    n_spokes = 8
    for i in range(n_spokes):
        theta = 2 * math.pi * i / n_spokes
        p1 = (int(cx + R * 0.22 * math.cos(theta)),
              int(cy + R * 0.22 * math.sin(theta)))
        p2 = (int(cx + R * 0.50 * math.cos(theta)),
              int(cy + R * 0.50 * math.sin(theta)))
        cv2.line(img, p1, p2, gold, 1, cv2.LINE_AA)

    # Center dot
    cv2.circle(img, (cx, cy), 6, bright, -1, cv2.LINE_AA)

    # Add glow for magical look
    img = _add_glow(img, blur_ksize=41, intensity=0.55)
    return img


if __name__ == "__main__":
    # Quick preview when run directly
    shield = build_shield(600)
    # Composite on a dark background for viewing
    bg = np.full((600, 600, 3), 20, dtype=np.uint8)
    alpha = shield[..., 3:4].astype(np.float32) / 255.0
    fg = shield[..., :3].astype(np.float32)
    out = (fg * alpha + bg.astype(np.float32) * (1 - alpha)).astype(np.uint8)
    cv2.imshow("Shield preview — press any key", out)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
