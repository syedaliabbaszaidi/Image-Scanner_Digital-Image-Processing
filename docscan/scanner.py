"""Image processing pipeline: page detection, perspective correction, enhancement.

Stages (same numbering as the proposal):
  2 preprocessing   grayscale + Gaussian blur
  3 edge detection  Canny + dilation
  4 page detection  contours -> polygon approximation -> four corners
  5 rectification   perspective transform (homography)
  6 enhancement     shadow removal, Otsu / adaptive thresholding
"""
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

MODES = ("color", "gray", "bw", "adaptive")


# ---------------------------------------------------------------- helpers
def order_corners(pts):
    """Return corners as top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()          # y - x
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)],
                     pts[np.argmax(s)], pts[np.argmax(d)]], np.float32)


def _odd(n):
    n = int(n)
    return n if n % 2 == 1 else n + 1


def _to_gray(img):
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


# --------------------------------------------------- stages 2-4: detection
def _quad_from_contour(contour, min_area):
    """Try to turn a contour into a convex 4-corner polygon."""
    peri = cv2.arcLength(contour, True)
    for eps in (0.02, 0.03, 0.04, 0.05):
        approx = cv2.approxPolyDP(contour, eps * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx) \
                and cv2.contourArea(approx) >= min_area:
            return approx.reshape(4, 2).astype(np.float32)
    return None


def _paper_contrast(gray, quad):
    """How much brighter the inside of a quadrilateral is than a ring around it.

    A real page is lighter than the desk, so the right quad scores highest.
    This rejects shadows, wood grain and quads that include part of the desk.
    """
    h, w = gray.shape
    inside = np.zeros((h, w), np.uint8)
    cv2.fillPoly(inside, [np.round(quad).astype(np.int32)], 1)
    k = _odd(max(5, w // 30))
    ring = cv2.dilate(inside, np.ones((k, k), np.uint8)) - inside
    core = cv2.erode(inside, np.ones((k, k), np.uint8))
    if ring.sum() == 0 or core.sum() == 0:
        return -255.0
    return float(gray[core > 0].mean() - gray[ring > 0].mean())


def find_page(image, max_side=800):
    """Locate the document in a photo.

    Several candidate quadrilaterals are collected (Canny contours and an
    Otsu brightness mask); the one that looks most like a sheet of paper
    (brighter than its surroundings) is chosen.

    Returns (corners or None, edge_map, method). Corners are in the
    coordinates of the original image.
    """
    h, w = image.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) \
        if scale < 1 else image.copy()
    gray = _to_gray(small)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    min_area, max_area = 0.15 * gray.size, 0.90 * gray.size    # a page filling >90% of the photo is treated as a failure
    candidates = []                                   # (quad, method)

    # Method A: Canny edges -> contours -> four-corner polygons
    edges = cv2.Canny(blur, 40, 120)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=2)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:12]:
        quad = _quad_from_contour(c, min_area)
        if quad is not None and cv2.contourArea(quad) < max_area:
            candidates.append((quad, "canny-contour"))

    # Method B: bright paper on a darker background (Otsu mask)
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k = _odd(max(9, gray.shape[1] // 40))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:3]:
        if min_area <= cv2.contourArea(c) < max_area:
            quad = _quad_from_contour(c, min_area)
            if quad is None:
                quad = cv2.boxPoints(cv2.minAreaRect(c)).astype(np.float32)
            if min_area <= cv2.contourArea(quad) < max_area:
                candidates.append((quad, "otsu-mask"))

    best, best_score, best_method = None, 8.0, "not-found"    # need contrast > 8 gray levels
    for quad, method in candidates:
        score = _paper_contrast(gray, quad)
        if score > best_score:
            best, best_score, best_method = quad, score, method
    if best is None:
        return None, edges, "not-found"
    return order_corners(best / scale), edges, best_method


# ------------------------------------------------ stage 5: rectification
def warp_page(image, corners, max_side=2400):
    """Perspective transform: map the four corners to a flat rectangle."""
    tl, tr, br, bl = order_corners(corners)
    width = max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))
    height = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))
    f = min(1.0, max_side / max(width, height))
    width, height = int(round(width * f)), int(round(height * f))
    dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], np.float32)
    matrix = cv2.getPerspectiveTransform(order_corners(corners), dst)
    return cv2.warpPerspective(image, matrix, (width, height), flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REPLICATE)


# --------------------------------------------------- stage 6: enhancement
def remove_shadows(channel):
    """Divide by an estimate of the background so uneven light disappears."""
    w = channel.shape[1]
    dil = cv2.dilate(channel, np.ones((_odd(max(7, w // 150)),) * 2, np.uint8))
    bg = cv2.medianBlur(dil, _odd(max(21, w // 50)))
    return cv2.divide(channel, bg, scale=255)


def enhance(image, mode="gray"):
    """mode: color | gray | bw (Otsu) | adaptive (local threshold)."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if mode == "color":
        if image.ndim == 2:
            return remove_shadows(image)
        return cv2.merge([remove_shadows(c) for c in cv2.split(image)])
    gray = remove_shadows(_to_gray(image))
    if mode == "gray":
        lo = np.percentile(gray, 2)
        return np.clip((gray.astype(np.float32) - lo) * 255.0 / max(255.0 - lo, 1), 0, 255).astype(np.uint8)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    if mode == "bw":
        return cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    block = _odd(max(31, gray.shape[1] // 25))
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, block, 15)


# ------------------------------------------------------------ pipeline
@dataclass
class ScanResult:
    original: np.ndarray
    corners: np.ndarray            # 4x2, original coordinates
    method: str                    # how corners were found ("manual", ...)
    edges: np.ndarray
    overlay: np.ndarray            # original with detected quadrilateral
    warped: np.ndarray             # straightened colour page
    enhanced: np.ndarray
    mode: str
    detected: bool                 # False if the whole image was used as a fallback
    timings: dict = field(default_factory=dict)


def draw_overlay(image, corners, color=(0, 200, 0)):
    out = image.copy()
    t = max(2, image.shape[1] // 300)
    pts = np.asarray(corners, np.int32).reshape(-1, 1, 2)
    cv2.polylines(out, [pts], True, color, t)
    for p in pts.reshape(-1, 2):
        cv2.circle(out, tuple(int(v) for v in p), t * 4, (0, 0, 255), -1)
    return out


class DocumentScanner:
    """Runs the whole pipeline and keeps every intermediate image."""

    def detect(self, image):
        return find_page(image)

    def process(self, image, corners=None, mode="gray"):
        timings = {}
        t0 = time.perf_counter()
        edges, method, detected = None, "manual", True
        if corners is None:
            corners, edges, method = find_page(image)
            if corners is None:
                h, w = image.shape[:2]
                corners = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
                detected = False
        else:
            corners = order_corners(corners)
            edges = find_page(image)[1]
        timings["detect"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        warped = warp_page(image, corners)
        timings["warp"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        enhanced = enhance(warped, mode)
        timings["enhance"] = time.perf_counter() - t0
        return ScanResult(image, corners, method, edges, draw_overlay(image, corners),
                          warped, enhanced, mode, detected, timings)

    def re_enhance(self, result, mode):
        result.enhanced = enhance(result.warped, mode)
        result.mode = mode
        return result
