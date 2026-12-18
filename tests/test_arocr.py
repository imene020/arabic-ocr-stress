import numpy as np
from arocr.corpus import lines
from arocr.render import render, degrade
from arocr.ocr import normalize, cer, wer, edit, preprocess, ocr


def test_corpus_has_all_registers():
    regs = {r for r, _ in lines(40)}
    assert regs == {"msa", "derja", "admin", "diacritics"}


def test_normalize():
    assert normalize("كِتَابٌ", strip_diacritics=True) == "كتاب"
    assert normalize("رقم ١٢٣") == "رقم 123"
    assert normalize("عـــلم") == "علم"


def test_metrics():
    assert edit("abc", "abd") == 1 and cer("abc", "abc") == 0
    assert wer("a b c", "a x c") == 1 / 3


def test_render_and_degrade_shapes():
    rng = np.random.default_rng(0)
    img = render("الذكاء الاصطناعي")
    for c in ["clean", "lowres", "blur", "noise", "skew", "jpeg", "photo"]:
        d = degrade(img, c, rng)
        assert d.size[0] > 20 and d.size[1] > 10


def test_tesseract_reads_clean_line():
    t = "الذكاء الاصطناعي في الجامعة"
    assert cer(normalize(t), normalize(ocr(render(t)))) < 0.15


def test_preprocess_binarises():
    a = np.asarray(preprocess(degrade(render("اللغة العربية"), "photo", np.random.default_rng(1))))
    assert set(np.unique(a)) <= {0, 255}
