# arabic-ocr-stress

**How Arabic OCR breaks under real capture conditions, script features and dialect, and how to tell when it is wrong.**

Arabic OCR is usually reported on clean printed pages. Documents people actually need read are phone photos, low-resolution scans, faxed forms, diacritised text and dialect. This project builds a controlled test bench with exact ground truth and measures Tesseract 5 (`ara` model) under each of these conditions.

## Test bench
- **Corpus** (`arocr/corpus.py`, written for this project): 120 lines in four registers: Modern Standard Arabic, **Tunisian dialect (Derja) in Arabic script**, administrative lines with numbers and dates, and **fully diacritised** sentences (tashkeel).
- **Rendering** (`arocr/render.py`): proper Arabic shaping with PIL + raqm (right-to-left, contextual letter forms), three fonts (sans, serif, bold).
- **Seven capture conditions**: clean, low resolution, blur, heavy noise, skew (3–6°), strong JPEG compression, and a *phone photo* (uneven lighting, tilt, blur, noise).
- **Methods**: raw Tesseract; a classical preprocessing chain (×2 upscaling, background flattening, median denoising, Otsu binarisation, projection-profile deskew); and an **adaptive** choice that runs both and keeps the output Tesseract is more confident about (no ground truth used).
- **Metrics**: character and word error rates (CER/WER) after Unicode normalisation (tatweel removed, Arabic-Indic digits unified), CER with and without diacritics, and how well Tesseract's word confidence flags its own errors (AUROC, precision/recall).

## Results (120 lines × 7 conditions)

**Character error rate by condition**

| condition | raw | preprocessed | adaptive |
|---|---|---|---|
| clean | 0.107 | 0.117 | **0.073** |
| low resolution | **0.084** | 0.184 | 0.086 |
| blur | 0.092 | 0.151 | **0.076** |
| heavy noise | 0.106 | 0.160 | **0.054** |
| skew | 0.209 | 0.111 | **0.073** |
| JPEG | 0.082 | 0.114 | **0.063** |
| phone photo | 0.439 | 0.160 | **0.134** |

**By register (raw, clean images):** administrative lines 0.002 · Tunisian dialect 0.038 · MSA 0.070 · **diacritised text 0.316** (0.219 even after removing the diacritics from both sides: tashkeel also corrupts the base letters).
**By font (raw, all conditions):** sans 0.099 · bold 0.158 · serif 0.222.

**Knowing when OCR is wrong:** 26% of words are wrong on degraded images. Tesseract's word confidence separates right from wrong words with **AUROC 0.91**: flagging words with confidence < 60 marks 22% of words for review and catches **71% of the errors with 84% precision**.

![CER by condition](results/cer.png)

**What the results show**
1. Phone photos are the real problem (CER 0.44 raw). Preprocessing cuts that by two-thirds, **but hurts clean and low-resolution images**, so applying it everywhere is a mistake.
2. Letting the engine's own confidence choose between the two outputs beats both on 6 of 7 conditions, with no labels.
3. Diacritised text is far harder than undiacritised text, and the font matters as much as the capture conditions.
4. Dialect in Arabic script is not harder at the character level for printed text; the difficulty for dialect is downstream (normalisation, NLP), not in recognition.
5. Word confidence is a cheap, effective way to route uncertain words to a human or to a language-model correction step.

## Limitations / next steps
- Synthetic printed lines: no handwriting, no multi-column layout, no mixed Arabic/French lines (common in Tunisian documents).
- Next: compare a neural OCR (e.g. TrOCR-style or Qari-OCR models) on the same bench, add Maghrebi fonts and handwritten samples, and test LLM post-correction only on low-confidence words.

## Reproducing the results

```bash
sudo apt install tesseract-ocr tesseract-ocr-ara
pip install -e . pytest
pytest -q
python run_all.py
```

`run_all.py` takes about 4 minutes on a CPU and writes the tables and figure to `results/`.
