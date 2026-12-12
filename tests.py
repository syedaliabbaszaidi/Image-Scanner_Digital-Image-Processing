"""Quick self-check: python tests.py"""
import unittest

import cv2
import numpy as np

from docscan import DocumentScanner, order_corners
from docscan.math_ocr import prepare_crop
from docscan.metrics import cer, latex_match, quad_iou, wer
from docscan.scanner import enhance


def fake_photo():
    img = np.full((600, 800, 3), 60, np.uint8)
    quad = np.array([[150, 80], [650, 120], [620, 520], [110, 480]], np.int32)
    cv2.fillPoly(img, [quad], (235, 235, 235))
    cv2.putText(img, "Hello scanner", (220, 300), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (20, 20, 20), 3)
    return img, quad.astype(np.float32)


class Tests(unittest.TestCase):
    def test_order_corners(self):
        pts = np.array([[500, 400], [10, 20], [490, 30], [5, 410]], np.float32)
        self.assertEqual(order_corners(pts).tolist(), [[10, 20], [490, 30], [500, 400], [5, 410]])

    def test_page_detection(self):
        img, quad = fake_photo()
        res = DocumentScanner().process(img)
        self.assertTrue(res.detected)
        self.assertGreater(quad_iou(res.corners, quad, img.shape), 0.95)
        self.assertEqual(res.enhanced.ndim, 2)

    def test_modes(self):
        img, _ = fake_photo()
        for m in ("color", "gray", "bw", "adaptive"):
            self.assertEqual(enhance(img, m).shape[:2], img.shape[:2])
        with self.assertRaises(ValueError):
            enhance(img, "nope")

    def test_metrics(self):
        self.assertEqual(cer("abc", "abc"), 0)
        self.assertAlmostEqual(cer("abcd", "abxd"), 0.25)
        self.assertAlmostEqual(wer("a b c d", "a b x d"), 0.25)
        self.assertTrue(latex_match("x^{2}", "x^2"))
        self.assertTrue(latex_match(r"\lim_{x\to 0}", r"\operatorname*{lim}_{x\to0}"))
        self.assertFalse(latex_match("x^2", "x_2"))

    def test_equation_crop_prep(self):
        crop = np.full((100, 300), 255, np.uint8)
        cv2.putText(crop, "x2", (100, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.5, 0, 3)
        out = prepare_crop(crop)
        self.assertLess(out.shape[1], 300)                         # margins trimmed
        with self.assertRaises(ValueError):
            prepare_crop(np.full((50, 50), 255, np.uint8))         # nothing to read


if __name__ == "__main__":
    unittest.main(verbosity=1)
