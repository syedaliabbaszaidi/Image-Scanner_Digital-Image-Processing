"""Save results: scanned PNG, PDF, text and LaTeX."""
import os

import cv2
from PIL import Image


def save_outputs(folder, stem, scanned, text="", equations=()):
    """Write <stem>.png, .pdf, _text.txt and (if any) _equations.tex. Returns paths."""
    os.makedirs(folder, exist_ok=True)
    paths = {}
    paths["png"] = os.path.join(folder, f"{stem}_scan.png")
    cv2.imwrite(paths["png"], scanned)
    rgb = cv2.cvtColor(scanned, cv2.COLOR_BGR2RGB) if scanned.ndim == 3 else scanned
    paths["pdf"] = os.path.join(folder, f"{stem}_scan.pdf")
    Image.fromarray(rgb).convert("RGB").save(paths["pdf"], "PDF", resolution=150.0)
    paths["txt"] = os.path.join(folder, f"{stem}_text.txt")
    with open(paths["txt"], "w", encoding="utf-8") as f:
        f.write(text)
    if equations:
        paths["tex"] = os.path.join(folder, f"{stem}_equations.tex")
        body = "\n\n".join("\\[\n" + e + "\n\\]" for e in equations)
        with open(paths["tex"], "w", encoding="utf-8") as f:
            f.write("\\documentclass{article}\n\\usepackage{amsmath}\n\\begin{document}\n"
                    + body + "\n\\end{document}\n")
    return paths
