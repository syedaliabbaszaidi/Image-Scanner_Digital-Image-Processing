"""Evaluation measures from the proposal: IoU, CER, WER and LaTeX comparison."""
import re

import cv2
import numpy as np


def quad_iou(quad_a, quad_b, shape):
    """Intersection over Union of two quadrilaterals (shape = image h, w)."""
    h, w = shape[:2]
    s = 0.25 if max(h, w) > 800 else 1.0
    size = (int(w * s) + 1, int(h * s) + 1)
    masks = []
    for q in (quad_a, quad_b):
        m = np.zeros(size[::-1], np.uint8)
        cv2.fillPoly(m, [np.round(np.asarray(q, np.float32) * s).astype(np.int32)], 1)
        masks.append(m)
    inter = np.logical_and(*masks).sum()
    union = np.logical_or(*masks).sum()
    return float(inter / union) if union else 0.0


def edit_distance(a, b):
    """Levenshtein distance for strings or lists."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def normalize_text(t):
    return " ".join(t.split())


def cer(reference, hypothesis):
    """Character error rate = (S + D + I) / N."""
    ref, hyp = normalize_text(reference), normalize_text(hypothesis)
    return edit_distance(ref, hyp) / max(len(ref), 1)


def wer(reference, hypothesis):
    ref, hyp = normalize_text(reference).split(), normalize_text(hypothesis).split()
    return edit_distance(ref, hyp) / max(len(ref), 1)


def normalize_latex(s):
    """Remove spacing commands and braces so x^2 and x^{2} compare equal."""
    s = re.sub(r"\\(?:operatorname\*?|mathrm)\{(sin|cos|tan|log|ln|lim|exp|max|min)\}", r"\\\1", s)  # \mathrm{sin} == \sin
    s = re.sub(r"\\(left|right|displaystyle|mathrm)", "", s)
    s = re.sub(r"\\[,;:! ]", "", s)
    return re.sub(r"[\s{}]", "", s)


def latex_match(truth, predicted):
    return normalize_latex(truth) == normalize_latex(predicted)


def latex_similarity(truth, predicted):
    a, b = normalize_latex(truth), normalize_latex(predicted)
    return 1 - edit_distance(a, b) / max(len(a), len(b), 1)
