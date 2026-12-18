# -*- coding: utf-8 -*-
"""Small, hand-written Arabic test corpus (no copyrighted text).

Three registers: Modern Standard Arabic (MSA), Tunisian dialect (Derja, in Arabic script),
and administrative lines with digits and dates. A diacritised subset tests tashkeel.
Sentences are composed from templates so the same words appear in different contexts.
"""
import random

MSA_SUBJ = ["الطالبة", "المهندس", "الباحثة", "الطبيب", "المعلمة", "الفريق", "المدير", "اللجنة"]
MSA_VERB = ["كتبت تقريرا عن", "درست بعناية", "قدمت عرضا حول", "راجعت نتائج", "ناقشت مشروع", "حللت بيانات"]
MSA_OBJ = ["الذكاء الاصطناعي", "جودة المياه", "الطاقة الشمسية", "صحة الأطفال", "التعليم الرقمي",
           "تغير المناخ", "الأمن السيبراني", "النقل العمومي", "الزراعة المستدامة", "اللغة العربية"]
MSA_TAIL = ["في الجامعة", "خلال الأسبوع الماضي", "أمام الجمهور", "قبل نهاية السنة", "مع زملائها", "بكل دقة"]

DERJA = ["شنوة أحوالك اليوم", "نحب نمشي للبحر غدوة", "الماكلة بنينة برشة", "ما عنديش وقت توة",
         "وين ماشي بالضبط", "الطقس سخون اليوم", "يعطيك الصحة على المعاونة", "باهي نتلاقاو بعد الخدمة",
         "قداش الحق متاع هذا", "نستناك قدام الكلية", "الكار ما جاتش للوقت", "عندي امتحان نهار الاثنين"]

ADMIN = ["رقم الملف {n} بتاريخ {d}", "المبلغ الجملي {a} دينار", "الهاتف {p}", "الفاتورة عدد {n} لسنة {y}",
         "تاريخ الولادة {d} بسوسة", "المرجع {n} الصفحة {k}"]

DIAC = ["ذَهَبَ الطَّالِبُ إِلَى المَكْتَبَةِ", "كَتَبَتِ البَاحِثَةُ مَقَالًا جَدِيدًا", "العِلْمُ نُورٌ وَالجَهْلُ ظَلَامٌ",
        "قَرَأْتُ الكِتَابَ فِي يَوْمَيْنِ", "سَافَرَ المُهَنْدِسُ إِلَى تُونِسَ", "تَعَلَّمْتُ البَرْمَجَةَ مُنْذُ سَنَوَاتٍ"]


def lines(n=120, seed=0):
    """Return a list of (register, text)."""
    r = random.Random(seed); out = []
    for i in range(n):
        k = i % 4
        if k == 0:
            t = " ".join([r.choice(MSA_SUBJ), r.choice(MSA_VERB), r.choice(MSA_OBJ), r.choice(MSA_TAIL)]); out.append(("msa", t))
        elif k == 1:
            out.append(("derja", r.choice(DERJA)))
        elif k == 2:
            t = r.choice(ADMIN).format(n=r.randint(100, 99999), d=f"{r.randint(1,28):02d}/{r.randint(1,12):02d}/{r.randint(1990,2026)}",
                                       a=f"{r.randint(10,9999)}.{r.randint(0,999):03d}", p=f"{r.randint(20,99)} {r.randint(100,999)} {r.randint(100,999)}",
                                       y=r.randint(2015, 2026), k=r.randint(1, 300))
            out.append(("admin", t))
        else:
            out.append(("diacritics", r.choice(DIAC)))
    return out
