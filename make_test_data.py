"""Create synthetic 'phone photos' of documents with known ground truth.

Real photos are better, but these let us measure page detection, OCR and
equation recognition automatically. Output folder: testdata/
  text_XX.jpg / math_XX.jpg   the photographs
  truth.json                  page corners, page text, equation LaTeX and boxes

Usage: python make_test_data.py [--n 12] [--seed 1] [--hard --out testdata_hard]
"""
import argparse
import io
import json
import os
import random
import textwrap

import cv2
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFont

PAGE_W, PAGE_H = 1240, 1754           # A4 at about 150 dpi
# DejaVu Serif ships with matplotlib, so this works on Windows, Linux and macOS
from matplotlib import font_manager
FONT = font_manager.findfont("DejaVu Serif")
FONT_BOLD = font_manager.findfont(font_manager.FontProperties(family="DejaVu Serif", weight="bold"))

PARAGRAPHS = [
    "Digital image processing studies how pictures are changed by a computer. A photograph is stored as a grid of numbers, and every operation works on those numbers.",
    "Edge detection finds places where brightness changes sharply. The Canny detector smooths the image, measures the gradient and keeps only thin, connected edges.",
    "A perspective transform maps four points of a tilted page to the corners of a flat rectangle. After this step the document looks as if it was scanned from above.",
    "Thresholding converts a gray image into black and white. When the light is uneven, a single threshold fails, so the background is estimated and removed first.",
    "Optical character recognition turns the pixels of printed letters into text. Its accuracy depends on resolution, contrast and how straight the lines of text are.",
    "Morphological operations use a small shape to grow or shrink regions. Opening removes tiny specks and closing fills small gaps in the strokes of letters.",
    "Gaussian blur averages each pixel with its neighbours using a bell shaped weight. It reduces noise but also softens edges, so the kernel size must be chosen carefully.",
    "The receipt shows the date, the shop name and the total amount. Students often photograph such papers and later need to search for the text inside them.",
    "A histogram counts how many pixels have each brightness value. Equalization spreads these values so that dark and bright regions become easier to separate.",
    "Contours are curves that join continuous points along a boundary. Approximating a contour with a polygon helps to find objects with a known shape, like a page.",
    "The camera was held at an angle, so the top of the page looks narrower than the bottom. Shadows from the hand also fall across the lower left corner.",
    "A good scanner application finds the page, straightens it, improves the contrast and saves a clean copy. The same steps are used by many popular mobile applications.",
]
TITLES = ["Lecture Notes", "Lab Report", "Meeting Summary", "Study Guide", "Course Handout", "Project Notes"]
EQUATIONS = [
    r"x=\frac{-b\pm\sqrt{b^{2}-4ac}}{2a}",
    r"\int_{0}^{1}x^{2}\,dx=\frac{1}{3}",
    r"E=mc^{2}",
    r"a^{2}+b^{2}=c^{2}",
    r"\sum_{k=1}^{n}k=\frac{n(n+1)}{2}",
    r"\frac{d}{dx}\sin x=\cos x",
    r"e^{i\pi}+1=0",
    r"A=\pi r^{2}",
    r"\lim_{x\to 0}\frac{\sin x}{x}=1",
    r"\sqrt{x^{2}+y^{2}}=r",
    r"f(x)=ax^{2}+bx+c",
    r"\log_{2}8=3",
]


def equation_image(latex, size=34):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    fig = Figure(figsize=(1, 1), dpi=150)
    FigureCanvasAgg(fig)
    fig.text(0.5, 0.5, f"${latex}$", fontsize=size, ha="center", va="center", math_fontfamily="cm")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0.05, facecolor="white")
    return Image.open(buf).convert("L")


def draw_paragraph(draw, text, y, font, width_chars=58, line_h=44, x=110):
    lines = textwrap.wrap(text, width_chars)
    for ln in lines:
        draw.text((x, y), ln, font=font, fill=20)
        y += line_h
    return y + 26, lines


def make_page(kind, rng, index):
    img = Image.new("L", (PAGE_W, PAGE_H), 248)
    d = ImageDraw.Draw(img)
    f, fb = ImageFont.truetype(FONT, 29), ImageFont.truetype(FONT_BOLD, 44)
    title = rng.choice(TITLES)
    d.text((110, 110), title, font=fb, fill=10)
    y, truth_lines = 210, [title]
    info = {"kind": kind}
    paras = rng.sample(PARAGRAPHS, 6 if kind == "text" else 2)
    for p in paras[: (6 if kind == "text" else 1)]:
        y, lines = draw_paragraph(d, p, y, f)
        truth_lines += lines
    if kind == "math":
        latex = EQUATIONS[index % len(EQUATIONS)]
        eq = equation_image(latex)
        x0, y0 = (PAGE_W - eq.width) // 2, y + 30
        box = (x0, y0, x0 + eq.width, y0 + eq.height)
        img.paste(ImageChops.multiply(img.crop(box), eq), (x0, y0))
        info.update(latex=latex, eq_box=[x0, y0, x0 + eq.width, y0 + eq.height])
        y = y0 + eq.height + 70
        y, lines = draw_paragraph(d, paras[1], y, f)
        truth_lines += lines
        info["text_lines"] = truth_lines
    else:
        info["text_lines"] = truth_lines
    return np.array(img), info


def make_background(rng, w, h):
    kind = rng.choice(["wood", "gray", "cloth", "light"])
    base = {"wood": (40, 70, 110), "gray": (120, 125, 130), "cloth": (110, 70, 50),
            "light": (175, 185, 190)}[kind]
    bg = np.empty((h, w, 3), np.float32)
    bg[:] = base
    noise = cv2.resize(np.random.default_rng(rng.randrange(10**6)).normal(0, 14, (h // 8, w // 8)).astype(np.float32), (w, h))
    if kind == "wood":
        stripes = np.sin(np.arange(h)[:, None] / 9.0 + noise[:, :1] * 0.1) * 14
        noise = noise + stripes
    return np.clip(bg + noise[..., None], 0, 255), kind


def make_photo(page, rng, W=1800, H=2400, hard=False):
    ph, pw = page.shape
    ang = np.deg2rad(rng.uniform(-12, 12))
    cx, cy = W / 2 + rng.uniform(-40, 40), H / 2 + rng.uniform(-40, 40)
    sc = rng.uniform(0.80, 0.90) * min(W / pw, H / ph)
    corners = np.float32([[0, 0], [pw, 0], [pw, ph], [0, ph]])
    c = corners - [pw / 2, ph / 2]
    rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    dst = (c @ rot.T) * sc + [cx, cy]
    dst += np.float32([[rng.uniform(-1, 1) * 0.05 * W, rng.uniform(-1, 1) * 0.04 * H] for _ in range(4)])
    dst = dst.astype(np.float32)
    M = cv2.getPerspectiveTransform(corners, dst)

    bg, bgkind = make_background(rng, W, H)
    page_rgb = cv2.cvtColor(page, cv2.COLOR_GRAY2BGR).astype(np.float32) * np.float32([0.97, 0.98, 1.0])
    warped = cv2.warpPerspective(page_rgb, M, (W, H), flags=cv2.INTER_AREA)
    mask = cv2.warpPerspective(np.full((ph, pw), 255, np.uint8), M, (W, H))
    shadow = cv2.GaussianBlur(cv2.dilate(mask, np.ones((9, 9), np.uint8)), (0, 0), 14)
    shadow = np.roll(shadow, (14, 10), axis=(0, 1)).astype(np.float32) / 255
    bg = bg * (1 - 0.45 * shadow[..., None])
    m = (mask.astype(np.float32) / 255)[..., None]
    img = warped * m + bg * (1 - m)

    # uneven light: smooth gradient and one soft shadow patch over the page
    gx, gy = np.meshgrid(np.linspace(0, 1, W), np.linspace(0, 1, H))
    gdir = rng.uniform(0, 2 * np.pi)
    light = 1.0 - (rng.uniform(0.30, 0.45) if hard else rng.uniform(0.12, 0.28)) * (np.cos(gdir) * gx + np.sin(gdir) * gy + 1) / 2
    px, py = rng.uniform(0.2, 0.8) * W, rng.uniform(0.2, 0.8) * H
    patch = np.exp(-(((np.arange(W)[None] - px) / (0.35 * W)) ** 2 + ((np.arange(H)[:, None] - py) / (0.25 * H)) ** 2))
    light = light * (1 - (rng.uniform(0.25, 0.5) if hard else rng.uniform(0.0, 0.25)) * patch)
    img = img * light[..., None]
    img = cv2.GaussianBlur(img, (0, 0), rng.uniform(1.1, 1.6) if hard else rng.uniform(0.6, 1.3))
    img += np.random.default_rng(rng.randrange(10**6)).normal(0, (rng.uniform(8, 14) if hard else rng.uniform(2, 6)), img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR), M, dst, bgkind


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12, help="photos per kind (text / math)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="testdata")
    ap.add_argument("--hard", action="store_true", help="smaller photos, more blur, noise and shadow")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = random.Random(a.seed)
    truth = {}
    for kind in ("text", "math"):
        for i in range(a.n):
            page, info = make_page(kind, rng, i)
            photo, M, dst, bg = make_photo(page, rng, *( (1400, 1870) if a.hard else (1800, 2400)), hard=a.hard)
            name = f"{kind}_{i + 1:02d}.jpg"
            cv2.imwrite(os.path.join(a.out, name), photo, [cv2.IMWRITE_JPEG_QUALITY, 90])
            info.update(corners=dst.tolist(), background=bg, page_size=[PAGE_W, PAGE_H])
            truth[name] = info
    with open(os.path.join(a.out, "truth.json"), "w") as f:
        json.dump(truth, f, indent=1)
    print(f"Created {len(truth)} photos in {a.out}/")


if __name__ == "__main__":
    main()
