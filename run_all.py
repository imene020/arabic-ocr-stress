"""Arabic OCR stress test: 120 lines x 7 conditions x {raw, preprocessed}, Tesseract 'ara'.
Writes results/results.json, results/cer.png, results/examples.png."""
import json, os, time
from collections import Counter, defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from arocr.corpus import lines
from arocr.render import render, degrade, FONTS
from arocr.ocr import ocr, ocr_words, preprocess, normalize, cer, wer

CONDS = ["clean", "lowres", "blur", "noise", "skew", "jpeg", "photo"]
N = 120


def main():
    os.makedirs("results", exist_ok=True); t0 = time.time()
    rng = np.random.default_rng(0)
    data = lines(N, seed=1); fonts = list(FONTS)
    rows = []; flag_y, flag_s = [], []
    for i, (reg, text) in enumerate(data):
        font = fonts[i % len(fonts)]
        base = render(text, font=font)
        ref = normalize(text)
        for c in CONDS:
            img = degrade(base, c, rng)
            cand = {}
            for meth, im in [("raw", img), ("preprocessed", preprocess(img))]:
                ws = ocr_words(im)
                hyp = normalize(" ".join(w for w, _ in ws))
                cand[meth] = (hyp, np.mean([cf for _, cf in ws]) if ws else 0.0)
            # adaptive: keep whichever output Tesseract is more confident about (no ground truth used)
            cand["adaptive"] = max(cand.values(), key=lambda v: v[1])
            for meth, (hyp, _) in cand.items():
                rows.append(dict(reg=reg, font=font, cond=c, meth=meth, cer=cer(ref, hyp), wer=wer(ref, hyp),
                                 cer_nodiac=cer(normalize(text, True), normalize(hyp, True))))
                if meth == "raw" and c != "clean":
                    refw = Counter(ref.split())
                    for w, conf in ocr_words(im):
                        w = normalize(w)
                        ok = refw[w] > 0
                        if ok:
                            refw[w] -= 1
                        flag_y.append(int(not ok)); flag_s.append(-conf)
        if i % 20 == 0:
            print(i, round(time.time() - t0), "s")

    def agg(key, filt=lambda r: True, metric="cer"):
        g = defaultdict(list)
        for r in rows:
            if filt(r):
                g[key(r)].append(r[metric])
        return {k: round(float(np.mean(v)), 3) for k, v in g.items()}

    out = {
        "n_lines": N, "conditions": CONDS,
        "CER_by_condition": {m: agg(lambda r: r["cond"], lambda r, m=m: r["meth"] == m) for m in ["raw", "preprocessed", "adaptive"]},
        "WER_by_condition": {m: agg(lambda r: r["cond"], lambda r, m=m: r["meth"] == m, "wer") for m in ["raw", "preprocessed", "adaptive"]},
        "CER_by_register_raw": agg(lambda r: r["reg"], lambda r: r["meth"] == "raw"),
        "CER_by_register_clean": agg(lambda r: r["reg"], lambda r: r["meth"] == "raw" and r["cond"] == "clean"),
        "diacritics_clean_CER_with_vs_without_tashkeel": {
            "with": agg(lambda r: 0, lambda r: r["reg"] == "diacritics" and r["cond"] == "clean" and r["meth"] == "raw").get(0),
            "without": agg(lambda r: 0, lambda r: r["reg"] == "diacritics" and r["cond"] == "clean" and r["meth"] == "raw", "cer_nodiac").get(0)},
        "CER_by_font_raw": agg(lambda r: r["font"], lambda r: r["meth"] == "raw"),
        "word_error_flagging": {"n_words": len(flag_y), "error_rate": round(float(np.mean(flag_y)), 3),
                                "AUROC_low_confidence_flags_errors": round(float(roc_auc_score(flag_y, flag_s)), 3)},
        "runtime_s": round(time.time() - t0)}
    # precision/recall of "conf < 60" rule
    fy, fs = np.array(flag_y), -np.array(flag_s)
    for thr in [40, 60, 80]:
        flagged = fs < thr
        out["word_error_flagging"][f"conf<{thr}"] = {"flagged_share": round(float(flagged.mean()), 3),
            "precision": round(float(fy[flagged].mean()) if flagged.any() else 0, 3),
            "recall": round(float(flagged[fy == 1].mean()), 3)}
    json.dump(out, open("results/results.json", "w"), indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=1, ensure_ascii=False))

    fig, ax = plt.subplots(figsize=(8.5, 3.6)); x = np.arange(len(CONDS))
    w = .27
    for k, (m, c) in enumerate([("raw", "#c0392b"), ("preprocessed", "#2471a3"), ("adaptive", "#117a65")]):
        ax.bar(x + (k - 1) * w, [out["CER_by_condition"][m][cc] for cc in CONDS], w, color=c, label=m)
    ax.set_xticks(x, CONDS); ax.set_ylabel("character error rate"); ax.legend(); ax.set_title("Tesseract (ara) on 120 Arabic lines")
    fig.tight_layout(); fig.savefig("results/cer.png", dpi=150)

    fig, axs = plt.subplots(len(CONDS), 1, figsize=(7, 9))
    base = render(data[0][1], "serif"); r2 = np.random.default_rng(3)
    for a, c in zip(axs, CONDS):
        a.imshow(degrade(base, c, r2), cmap="gray"); a.set_title(c, fontsize=8, loc="left"); a.axis("off")
    fig.tight_layout(); fig.savefig("results/examples.png", dpi=100)


if __name__ == "__main__":
    main()
