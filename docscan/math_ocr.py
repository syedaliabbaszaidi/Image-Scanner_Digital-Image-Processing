"""Printed mathematical expression -> LaTeX using the pretrained pix2tex model.

The user selects the equation area (a crop). Tesseract cannot read the
two-dimensional layout of fractions and powers, so a separate image-to-LaTeX
model is used. The model is loaded only when first needed.
"""
import io

import cv2
import numpy as np


def prepare_crop(image, pad=12):
    """Clean a crop before recognition.

    1. gray, dark text on light background
    2. light Gaussian blur and Otsu threshold -> pure black ink on white
       (the model was trained on clean renderings; on blurred, noisy photos
        binarising raised exact matches from 2 to 10 of 12 in our tests)
    3. trim empty margins and add white padding
    """
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if gray.mean() < 127:                       # light text on dark background
        gray = 255 - gray
    _, binary = cv2.threshold(cv2.GaussianBlur(gray, (3, 3), 0), 0, 255,
                              cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ys, xs = np.nonzero(binary == 0)
    if len(xs) < 20:
        raise ValueError("No equation found in the selected area.")
    crop = binary[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    return cv2.copyMakeBorder(crop, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)


class MathRecognizer:
    def __init__(self):
        self._model = None

    @staticmethod
    def available():
        try:
            import pix2tex.cli  # noqa: F401
            return True
        except Exception:
            return False

    def _load(self):
        if self._model is None:
            try:
                from pix2tex.cli import LatexOCR
            except ImportError as e:
                raise RuntimeError("pix2tex is not installed. Run: pip install pix2tex") from e
            self._model = LatexOCR()            # downloads weights on first use (about 115 MB)
            # pix2tex samples its output; a very low temperature makes it (almost) greedy,
            # so the same image always gives the same LaTeX.
            self._model.args.temperature = 1e-3
        return self._model

    def recognize(self, image):
        """Return the LaTeX string for an equation crop (BGR or gray array)."""
        from PIL import Image
        crop = prepare_crop(image)
        pil = Image.fromarray(crop).convert("RGB")
        return self._load()(pil).strip()


def render_latex(latex, fontsize=28):
    """Draw LaTeX with matplotlib mathtext for a quick preview.

    Returns a BGR image, or None if mathtext cannot draw it (mathtext supports
    only part of LaTeX, so None does not always mean the LaTeX is wrong).
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    try:
        fig = Figure(figsize=(1, 1), dpi=150)
        FigureCanvasAgg(fig)
        fig.text(0.5, 0.5, f"${latex}$", fontsize=fontsize, ha="center", va="center",
                 math_fontfamily="cm")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0.15, facecolor="white")
    except Exception:
        return None
    return cv2.imdecode(np.frombuffer(buf.getvalue(), np.uint8), cv2.IMREAD_COLOR)
