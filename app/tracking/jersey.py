"""
Best-effort jersey-number recognition.

Honest scope: jersey numbers are usually unreadable at broadcast distance, so this is an
optional enrichment. It uses an ONNX OCR backend (rapidocr-onnxruntime) **if installed**;
otherwise it is silently disabled and players are identified by team + track ID only.

Enable with:  uv pip install rapidocr-onnxruntime
"""
from __future__ import annotations
import logging
import re

import numpy as np
from PIL import Image

log = logging.getLogger(__name__)

_DIGITS = re.compile(r"^\d{1,2}$")


class JerseyReader:
    def __init__(self, min_box_h: int = 90, conf_floor: float = 0.55):
        self.min_box_h = min_box_h
        self.conf_floor = conf_floor
        self._ocr = None
        self.available = False
        try:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore
            self._ocr = RapidOCR()
            self.available = True
            log.info("jersey OCR enabled (rapidocr-onnxruntime)")
        except Exception:
            log.warning("jersey OCR disabled — install rapidocr-onnxruntime to enable numbers")

    def read(self, img: np.ndarray, box: list[float]) -> str | None:
        """Return a 1-2 digit jersey number if confidently read on a large-enough player, else None."""
        if not self.available:
            return None
        x1, y1, x2, y2 = box
        if (y2 - y1) < self.min_box_h:
            return None
        # Upper-back/front torso region where numbers sit
        h, w = img.shape[:2]
        cx1 = int(max(0, x1 + 0.2 * (x2 - x1))); cx2 = int(min(w, x2 - 0.2 * (x2 - x1)))
        cy1 = int(max(0, y1 + 0.2 * (y2 - y1))); cy2 = int(min(h, y1 + 0.55 * (y2 - y1)))
        if cx2 <= cx1 or cy2 <= cy1:
            return None
        crop = img[cy1:cy2, cx1:cx2]
        # upscale small crops for OCR
        pil = Image.fromarray(crop)
        if pil.height < 64:
            scale = 64 / pil.height
            pil = pil.resize((int(pil.width * scale), 64), Image.BILINEAR)
        try:
            result, _ = self._ocr(np.asarray(pil))
        except Exception:
            return None
        if not result:
            return None
        for _box, text, score in result:
            t = text.strip()
            if _DIGITS.match(t) and float(score) >= self.conf_floor:
                return t
        return None
