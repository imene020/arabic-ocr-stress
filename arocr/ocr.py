"""Tesseract (ara) OCR, a classical preprocessing chain, and word-confidence error flagging."""
import re
import unicodedata
import numpy as np
import pytesseract
from PIL import Image, ImageFilter, ImageOps
from scipy import ndimage as ndi

DIAC = re.compile("[\u064B-\u0652\u0670]")


def normalize(s, strip_diacritics=False):
    s = unicodedata.normalize("NFKC", s)
    s = s.replace("\u0640", "")                        # tatweel
    s = re.sub("[\u0660-\u0669]", lambda m: str(ord(m.group()) - 0x0660), s)  # Arabic-Indic digits -> ASCII
    if strip_diacritics:
        s = DIAC.sub("", s)
    return " ".join(s.split())


def ocr(img, psm=7):
    return pytesseract.image_to_string(img, lang="ara", config=f"--psm {psm}").strip()


def ocr_words(img, psm=7):
    d = pytesseract.image_to_data(img, lang="ara", config=f"--psm {psm}", output_type=pytesseract.Output.DICT)
    return [(w, float(c)) for w, c in zip(d["text"], d["conf"]) if w.strip()]


def _deskew(arr):
    best, best_a = -1, 0.0
    ink = arr < 128
    for a in np.arange(-8, 8.01, 0.5):
        prof = ndi.rotate(ink.astype(float), a, reshape=False, order=0).sum(1)
        s = (prof ** 2).sum()
        if s > best:
            best, best_a = s, a
    return best_a


def preprocess(img):
    """Upscale x2, background flattening, light median denoise, Otsu binarisation, deskew."""
    a = img.convert("L")
    a = a.resize((a.width * 2, a.height * 2), Image.LANCZOS)
    arr = np.asarray(a, np.float32)
    bg = ndi.grey_closing(arr, size=(31, 31))
    arr = np.clip(arr / (bg + 1) * 255, 0, 255)
    arr = ndi.median_filter(arr, 3)
    hist = np.bincount(arr.astype(np.uint8).ravel(), minlength=256).astype(float); p = hist / hist.sum()
    w = np.cumsum(p); mu = np.cumsum(p * np.arange(256)); mt = mu[-1]
    between = (mt * w - mu) ** 2 / (w * (1 - w) + 1e-12); t = int(np.nanargmax(between))
    bw = np.where(arr > t, 255, 0).astype(np.uint8)
    ang = _deskew(bw)
    if abs(ang) > 0.4:
        bw = ndi.rotate(bw, ang, reshape=True, order=0, cval=255)
    return Image.fromarray(bw.astype(np.uint8))


def edit(a, b):
    m, n = len(a), len(b); d = list(range(n + 1))
    for i in range(1, m + 1):
        prev, d[0] = d[0], i
        for j in range(1, n + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
            prev = cur
    return d[n]


def cer(ref, hyp):
    return edit(ref, hyp) / max(len(ref), 1)


def wer(ref, hyp):
    return edit(ref.split(), hyp.split()) / max(len(ref.split()), 1)
