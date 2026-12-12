"""Text recognition with Tesseract."""
import os
import re
import shutil

import cv2

_WINDOWS_PATHS = (r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                  r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe")


def _find_tesseract():
    import pytesseract
    cmd = os.environ.get("TESSERACT_CMD")
    if not cmd and not shutil.which("tesseract"):
        cmd = next((p for p in _WINDOWS_PATHS if os.path.exists(p)), None)
    if cmd:
        pytesseract.pytesseract.tesseract_cmd = cmd
    return pytesseract


def tesseract_available():
    try:
        _find_tesseract().get_tesseract_version()
        return True
    except Exception:
        return False


def clean_text(text):
    """Remove trailing spaces, repeated spaces and long runs of blank lines."""
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.splitlines()]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def extract_text(image, lang="eng", psm=3, min_width=1600):
    """Run Tesseract. Small images are enlarged first because the engine
    works best when characters are at least about 20 pixels tall."""
    pytesseract = _find_tesseract()
    if image.shape[1] < min_width:
        f = min_width / image.shape[1]
        image = cv2.resize(image, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
    try:
        raw = pytesseract.image_to_string(image, lang=lang, config=f"--psm {psm}")
    except pytesseract.TesseractNotFoundError as e:
        raise RuntimeError("Tesseract is not installed. Install it from "
                           "https://github.com/UB-Mannheim/tesseract/wiki (Windows) "
                           "or 'sudo apt install tesseract-ocr' (Linux), or set TESSERACT_CMD.") from e
    return clean_text(raw)
