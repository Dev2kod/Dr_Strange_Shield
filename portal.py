"""Dr. Strange portal — fiery orange ring with a galaxy visible through it.

- build_galaxy(size)       : BGR image of a violet/blue nebula + stars
- build_portal_ring(size)  : BGRA image of just the sparking ring (center transparent)
- render_portal(...)       : BGRA composite ready to overlay on a video frame
"""

import math
import numpy as np
import cv2

from shield import _add_glow


# Cache of size-dependent arrays to avoid per-frame allocation. Keys are
# integer sizes. Values are pre-computed buffers used by the renderers.
_THETA_CACHE: dict[int, np.ndarray] = {}
_FILL_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def _quant_size(size: int) -> int:
    """Snap sizes to multiples of 8 so per-size caches don't explode."""
    s = max(16, int(size))
    return max(16, (s // 8) * 8)


def _theta_base(size: int) -> np.ndarray:
    arr = _THETA_CACHE.get(size)
    if arr is None:
        yy, xx = np.indices((size, size), dtype=np.float32)
        c = size / 2.0
        arr = np.degrees(np.arctan2(yy - c, xx - c))
        _THETA_CACHE[size] = arr
    return arr


def _fill_base(size: int) -> tuple[np.ndarray, np.ndarray]:
    """Cached (fill_bgra_with_alpha255, soft_circular_mask) for dark interior."""
    pair = _FILL_CACHE.get(size)
    if pair is not None:
        return pair
    yy, xx = np.indices((size, size), dtype=np.float32)
    c = size / 2.0
    r = np.sqrt((xx - c) ** 2 + (yy - c) ** 2) / (size / 2)
    grad = np.clip(1.0 - r, 0.0, 1.0) ** 1.3

    fill = np.zeros((size, size, 4), dtype=np.uint8)
    fill[..., 0] = (grad * 85).astype(np.uint8)   # B
    fill[..., 1] = (grad * 10).astype(np.uint8)   # G
    fill[..., 2] = (grad * 45).astype(np.uint8)   # R

    mask = np.zeros((size, size), dtype=np.uint8)
    cv2.circle(mask, (size // 2, size // 2), int(size * 0.43),
               255, -1, cv2.LINE_AA)
    k = max(3, size // 40)
    k = k + 1 if k % 2 == 0 else k
    mask = cv2.GaussianBlur(mask, (k, k), 0)

    _FILL_CACHE[size] = (fill, mask)
    return fill, mask


# --------------------------------------------------------------------------
def build_galaxy(size: int = 768, seed: int = 42) -> np.ndarray:
    """Deep-space galaxy texture: black/violet/blue nebulae with stars (BGR)."""
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size, 3), dtype=np.uint8)
    # Base: nearly black with a slight violet tint
    img[:] = (6, 0, 4)

    # Subtle radial violet glow toward the centre
    yy, xx = np.ogrid[:size, :size]
    cx, cy = size / 2, size / 2
    r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / (size / 2)
    glow = np.clip(1.1 - r, 0, 1) ** 2
    img[..., 0] = np.clip(img[..., 0].astype(np.float32) + glow * 70, 0, 255).astype(np.uint8)
    img[..., 1] = np.clip(img[..., 1].astype(np.float32) + glow * 12, 0, 255).astype(np.uint8)
    img[..., 2] = np.clip(img[..., 2].astype(np.float32) + glow * 45, 0, 255).astype(np.uint8)

    # Nebula cloud blobs — dark-side palette only
    palette = [
        ( 90,  25, 110),  # BGR — dark purple
        (120,  40, 150),  # violet
        ( 70,  15,  95),  # deep purple
        ( 40,   5,  60),  # almost black-violet
        (130,  60, 170),  # dim magenta
        ( 55,  15,  90),  # shadow violet
        ( 80,  35, 130),  # dusty purple
    ]
    for _ in range(18):
        px = int(rng.integers(size // 6, size - size // 6))
        py = int(rng.integers(size // 6, size - size // 6))
        rad = int(rng.integers(size // 8, size // 3))
        color = palette[int(rng.integers(0, len(palette)))]
        overlay = np.zeros_like(img)
        cv2.circle(overlay, (px, py), rad, color, -1)
        overlay = cv2.GaussianBlur(overlay, (0, 0), rad / 2.5)
        img = cv2.addWeighted(img, 1.0, overlay, 0.28, 0)

    # Tiny background stars — fewer and dimmer
    n_stars = 350
    sx = rng.integers(0, size, n_stars)
    sy = rng.integers(0, size, n_stars)
    sb = rng.integers(80, 200, n_stars).astype(np.uint8)
    img[sy, sx] = np.stack([sb, sb, sb], axis=-1)

    # A few brighter stars with soft halos
    for _ in range(28):
        x = int(rng.integers(6, size - 6))
        y = int(rng.integers(6, size - 6))
        rad = int(rng.integers(1, 3))
        cv2.circle(img, (x, y), rad + 2, (120, 120, 170), 1, cv2.LINE_AA)
        cv2.circle(img, (x, y), rad, (220, 220, 230), -1, cv2.LINE_AA)

    # Faint directional band (galactic plane)
    band = np.zeros_like(img)
    cv2.ellipse(band, (size // 2, size // 2), (size // 2, size // 8),
                25, 0, 360, (110, 40, 120), -1)
    band = cv2.GaussianBlur(band, (0, 0), size / 12)
    img = cv2.addWeighted(img, 1.0, band, 0.18, 0)

    # Edge vignette — darken the outer ring of the galaxy
    vignette = np.clip(1.0 - np.clip(r - 0.25, 0, 1) * 1.1, 0, 1)[..., None]
    img = (img.astype(np.float32) * vignette).clip(0, 255).astype(np.uint8)

    # Overall darken pass
    img = (img.astype(np.float32) * 0.55).clip(0, 255).astype(np.uint8)

    return img


# --------------------------------------------------------------------------
def build_portal_ring(size: int = 512) -> np.ndarray:
    """Fiery orange ring with sparks — transparent interior (BGRA)."""
    img = np.zeros((size, size, 4), dtype=np.uint8)
    cx, cy = size // 2, size // 2
    R = size // 2 - 14
    inner_R = int(R * 0.80)

    orange = (0, 140, 255, 255)   # BGRA
    bright = (80, 220, 255, 255)
    hot = (30, 200, 255, 255)

    # Main ring bands
    cv2.circle(img, (cx, cy), R, orange, 10, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), int(R * 0.93), hot, 3, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), inner_R, bright, 4, cv2.LINE_AA)

    # Radial sparks between inner_R and slightly outside R
    rng = np.random.default_rng(11)
    spark_colors = [(0, 160, 255, 255), (40, 230, 255, 255), (0, 110, 220, 255)]
    for _ in range(260):
        theta = float(rng.uniform(0, 2 * math.pi))
        r1 = inner_R + float(rng.uniform(-14, -2))
        r2 = R + float(rng.uniform(-4, 20))
        p1 = (int(cx + r1 * math.cos(theta)), int(cy + r1 * math.sin(theta)))
        p2 = (int(cx + r2 * math.cos(theta)), int(cy + r2 * math.sin(theta)))
        col = spark_colors[int(rng.integers(0, len(spark_colors)))]
        cv2.line(img, p1, p2, col, 1, cv2.LINE_AA)

    # Rune circles around outside
    n_runes = 30
    for i in range(n_runes):
        theta = 2 * math.pi * i / n_runes
        px = int(cx + (R + 10) * math.cos(theta))
        py = int(cy + (R + 10) * math.sin(theta))
        cv2.circle(img, (px, py), 5, (0, 180, 255, 220), 1, cv2.LINE_AA)

    # Glow for the fire
    img = _add_glow(img, 51, 0.8)
    return img


# --------------------------------------------------------------------------
def render_arc_ring(
    ring_tex: np.ndarray,
    size: int,
    ring_angle: float,
    start_deg: float,
    sweep_deg: float,
) -> np.ndarray:
    """Render only the arc [start_deg, start_deg + sweep_deg] of the ring.

    Interior of the portal is transparent — only the fire shows. Used while
    the user is drawing the portal with circular hand motion.
    """
    size = _quant_size(size)
    sweep_deg = max(0.0, min(360.0, float(sweep_deg)))

    ring_scaled = cv2.resize(ring_tex, (size, size), interpolation=cv2.INTER_LINEAR)
    M = cv2.getRotationMatrix2D((size / 2, size / 2), ring_angle, 1.0)
    ring_rot = cv2.warpAffine(
        ring_scaled, M, (size, size), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0),
    )

    if sweep_deg >= 359.5:
        return ring_rot

    # Build angular mask in [0,1] using the cached per-size theta grid
    theta = (_theta_base(size) - start_deg) % 360.0
    mask = (theta <= sweep_deg).astype(np.float32)

    # Soften leading edge (tip of the drawn arc)
    k = max(3, size // 60)
    k = k + 1 if k % 2 == 0 else k
    mask = cv2.GaussianBlur(mask, (k, k), 0)

    out = ring_rot.copy()
    out[..., 3] = (out[..., 3].astype(np.float32) * mask).clip(0, 255).astype(np.uint8)
    return out


# --------------------------------------------------------------------------
def render_closed_portal(
    ring_tex: np.ndarray,
    size: int,
    ring_angle: float,
    interior_alpha: float,
) -> np.ndarray:
    """Portal with the fiery ring + a dark black-violet radial interior.

    interior_alpha controls the fade-in of the violet fill (0..1). The ring
    itself is always fully drawn; overall fade-out is handled by the caller
    via apply_alpha_fade on the whole BGRA.
    """
    size = _quant_size(size)
    interior_alpha = max(0.0, min(1.0, float(interior_alpha)))

    # --- Dark violet radial fill (RGB + mask are cached per size) ---
    fill_base, mask = _fill_base(size)
    fill = fill_base.copy()
    fill[..., 3] = (mask.astype(np.float32) * interior_alpha
                    ).clip(0, 255).astype(np.uint8)

    # --- Fiery ring on top ---
    ring_scaled = cv2.resize(ring_tex, (size, size), interpolation=cv2.INTER_LINEAR)
    M = cv2.getRotationMatrix2D((size / 2, size / 2), ring_angle, 1.0)
    ring_rot = cv2.warpAffine(
        ring_scaled, M, (size, size), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0),
    )

    # Composite ring over fill
    ring_a = ring_rot[..., 3:4].astype(np.float32) / 255.0
    fill_a = fill[..., 3:4].astype(np.float32) / 255.0
    final_a = 1 - (1 - ring_a) * (1 - fill_a)
    ring_rgb = ring_rot[..., :3].astype(np.float32)
    fill_rgb = fill[..., :3].astype(np.float32)
    out_rgb = ring_rgb * ring_a + fill_rgb * (1 - ring_a)

    out = np.zeros((size, size, 4), dtype=np.uint8)
    out[..., :3] = out_rgb.astype(np.uint8)
    out[..., 3] = (final_a.squeeze() * 255).clip(0, 255).astype(np.uint8)
    return out


# --------------------------------------------------------------------------
def render_portal(
    ring_tex: np.ndarray,
    galaxy_tex: np.ndarray,
    size: int,
    ring_angle: float,
    galaxy_angle: float,
) -> np.ndarray:
    """Composite a portal (BGRA) — galaxy inside, ring on top."""
    size = max(16, int(size))

    # Rotate galaxy texture slowly for an 'alive' interior
    gh, gw = galaxy_tex.shape[:2]
    M_g = cv2.getRotationMatrix2D((gw / 2, gh / 2), galaxy_angle, 1.0)
    gal_rot = cv2.warpAffine(galaxy_tex, M_g, (gw, gh), flags=cv2.INTER_LINEAR)

    # Centre-crop a square and scale to target size
    side = min(gw, gh)
    y0 = (gh - side) // 2
    x0 = (gw - side) // 2
    gal_sq = gal_rot[y0:y0 + side, x0:x0 + side]
    gal_scaled = cv2.resize(gal_sq, (size, size), interpolation=cv2.INTER_LINEAR)

    # Circular mask with soft edge for the galaxy interior
    mask = np.zeros((size, size), dtype=np.uint8)
    cv2.circle(mask, (size // 2, size // 2), int(size * 0.43), 255, -1, cv2.LINE_AA)
    k = max(3, size // 40)
    k = k + 1 if k % 2 == 0 else k
    mask = cv2.GaussianBlur(mask, (k, k), 0)

    # Scale + rotate the ring
    ring_scaled = cv2.resize(ring_tex, (size, size), interpolation=cv2.INTER_LINEAR)
    M_r = cv2.getRotationMatrix2D((size / 2, size / 2), ring_angle, 1.0)
    ring_rot = cv2.warpAffine(
        ring_scaled, M_r, (size, size), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0),
    )

    # Compose
    out = np.zeros((size, size, 4), dtype=np.uint8)
    out[..., :3] = gal_scaled
    out[..., 3] = mask

    ring_a = ring_rot[..., 3:4].astype(np.float32) / 255.0
    gal_a = out[..., 3:4].astype(np.float32) / 255.0
    final_a = 1 - (1 - ring_a) * (1 - gal_a)

    ring_rgb = ring_rot[..., :3].astype(np.float32)
    gal_rgb = out[..., :3].astype(np.float32)
    blended = ring_rgb * ring_a + gal_rgb * (1 - ring_a)
    out[..., :3] = blended.astype(np.uint8)
    out[..., 3] = (final_a.squeeze() * 255).clip(0, 255).astype(np.uint8)

    return out


# --------------------------------------------------------------------------
if __name__ == "__main__":
    # Preview: black background with a full portal
    gal = build_galaxy(768)
    ring = build_portal_ring(512)
    frame = np.full((720, 1280, 3), 20, dtype=np.uint8)
    portal = render_portal(ring, gal, 520, ring_angle=0, galaxy_angle=0)
    # Alpha composite
    H, W = frame.shape[:2]
    ph, pw = portal.shape[:2]
    x0 = W // 2 - pw // 2
    y0 = H // 2 - ph // 2
    a = portal[..., 3:4].astype(np.float32) / 255.0
    roi = frame[y0:y0 + ph, x0:x0 + pw].astype(np.float32)
    frame[y0:y0 + ph, x0:x0 + pw] = (
        portal[..., :3].astype(np.float32) * a + roi * (1 - a)
    ).astype(np.uint8)
    cv2.imshow("Portal preview — press any key", frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
