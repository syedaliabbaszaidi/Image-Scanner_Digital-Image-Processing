"""Command-line scanner.

Examples
  python scan.py photo.jpg                       scan, extract text, save in ./output
  python scan.py photo.jpg --mode bw --out out   black-and-white scan
  python scan.py photo.jpg --eq 200,900,800,160  also read the equation in that box
                                                 (x,y,width,height in the straightened page)
  python scan.py photo.jpg --corners 120,80,1500,140,1550,2100,90,2050   manual corners
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np

from docscan import DocumentScanner
from docscan.export import save_outputs
from docscan.math_ocr import MathRecognizer
from docscan.ocr import extract_text
from docscan.scanner import MODES


def main():
    ap = argparse.ArgumentParser(description="Smart Document Scanner with OCR")
    ap.add_argument("image")
    ap.add_argument("--out", default="output", help="output folder (default: output)")
    ap.add_argument("--mode", choices=MODES, default="gray", help="enhancement mode (default: gray)")
    ap.add_argument("--corners", help="8 numbers x1,y1,...,x4,y4 if automatic detection fails")
    ap.add_argument("--eq", action="append", default=[], metavar="X,Y,W,H",
                    help="equation box in the straightened page; can be repeated")
    ap.add_argument("--no-text", action="store_true", help="skip text OCR")
    ap.add_argument("--stages", action="store_true", help="also save every intermediate image")
    a = ap.parse_args()

    img = cv2.imread(a.image)
    if img is None:
        sys.exit(f"Cannot open image: {a.image}")
    corners = None
    if a.corners:
        corners = np.array([float(v) for v in a.corners.split(",")], np.float32).reshape(4, 2)

    t0 = time.perf_counter()
    res = DocumentScanner().process(img, corners, a.mode)
    if not res.detected:
        print("Warning: page not found, the whole photo was used. Try --corners.")
    print(f"Page found by '{res.method}'; straightened size {res.enhanced.shape[1]}x{res.enhanced.shape[0]}")

    text = ""
    if not a.no_text:
        text = extract_text(res.enhanced)
        print("\n----- text -----\n" + text + "\n----------------")

    equations = []
    if a.eq:
        if not MathRecognizer.available():
            print("pix2tex is not installed, so equations were skipped (pip install pix2tex).")
        else:
            rec = MathRecognizer()
            for box in a.eq:
                x, y, w, h = (int(float(v)) for v in box.split(","))
                latex = rec.recognize(res.enhanced[y:y + h, x:x + w])
                equations.append(latex)
                print("equation:", latex)

    stem = os.path.splitext(os.path.basename(a.image))[0]
    paths = save_outputs(a.out, stem, res.enhanced, text, equations)
    if a.stages:
        for name, im in (("1_detected", res.overlay), ("2_edges", res.edges), ("3_straightened", res.warped)):
            p = os.path.join(a.out, f"{stem}_{name}.png")
            cv2.imwrite(p, im)
            paths[name] = p
    print(f"Done in {time.perf_counter() - t0:.1f} s. Saved:")
    for p in paths.values():
        print("  ", p)


if __name__ == "__main__":
    main()
