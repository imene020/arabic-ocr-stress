"""Render Arabic lines (PIL + raqm shaping) and degrade them like scans or phone photos."""
import io
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

FONTS = {"sans": "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
         "serif": "/usr/share/fonts/truetype/freefont/FreeSerif.ttf",
         "sans-bold": "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"}


def render(text, font="sans", size=40, pad=20):
    f = ImageFont.truetype(FONTS[font], size)
    tmp = ImageDraw.Draw(Image.new("L", (10, 10)))
    x0, y0, x1, y1 = tmp.textbbox((0, 0), text, font=f, direction="rtl", language="ar")
    img = Image.new("L", (x1 - x0 + 2 * pad, y1 - y0 + 2 * pad), 255)
    ImageDraw.Draw(img).text((pad - x0, pad - y0), text, font=f, fill=0, direction="rtl", language="ar")
    return img


def degrade(img, cond, rng):
    """Conditions: clean, lowres, blur, noise, skew, jpeg, photo (uneven light + blur + noise + tilt)."""
    a = img
    if cond == "lowres":
        w, h = a.size; a = a.resize((int(w * .38), int(h * .38)), Image.BILINEAR)
    if cond in ("blur", "photo"):
        a = a.filter(ImageFilter.GaussianBlur(1.6 if cond == "blur" else 1.0))
    if cond in ("skew", "photo"):
        a = a.rotate(rng.uniform(3, 6) * rng.choice([-1, 1]), expand=True, fillcolor=255, resample=Image.BILINEAR)
    arr = np.asarray(a, np.float32)
    if cond == "photo":
        h, w = arr.shape; gx = np.linspace(0, 1, w)[None, :]; gy = np.linspace(0, 1, h)[:, None]
        light = 0.55 + 0.45 * (gx * rng.uniform(.3, 1) + gy * rng.uniform(0, .5)) / 1.5
        arr = arr * light + (1 - light) * 90
    if cond in ("noise", "photo"):
        arr = arr + rng.normal(0, 38 if cond == "noise" else 18, arr.shape)
    a = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    if cond == "jpeg":
        w, h = a.size; a = a.resize((int(w * .6), int(h * .6)))
        buf = io.BytesIO(); a.save(buf, "JPEG", quality=12); a = Image.open(buf).convert("L")
    return a
