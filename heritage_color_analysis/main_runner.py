# -*- coding: utf-8 -*-
"""المشغّل الرئيسي لدورة التحليل."""

from pathlib import Path
from itertools import combinations

import json
import pandas as pd
from IPython.display import display

from .arabic_utils import ar
from .config import OUTPUT_DIR, get_image_paths
from .pipeline import analyze_one, compare_palettes, json_safe

def main():
    outdir = Path(OUTPUT_DIR)
    outdir.mkdir(parents=True, exist_ok=True)

    image_paths = get_image_paths()

    print(ar("بدء تحليل ألوان التراث الثقافي..."))
    print(ar(f"عدد الصور المدخلة: {len(image_paths)}"))

    results = {}
    tags = []

    for index, image_path in enumerate(image_paths, start=1):
        tag = f"الصورة_{index}"
        tags.append(tag)
        print("\n" + "=" * 65)
        print(ar(f"بدء تحليل {tag}"))
        print("=" * 65)

        results[tag] = analyze_one(
            image_path,
            tag,
            outdir,
        )

        print(ar(f"اكتمل تحليل {tag}."))

    comparisons = {}

    if len(tags) >= 2:
        print("\n" + "=" * 65)
        print(ar("بدء مقارنة الباليت اللونية بين الصور..."))
        print("=" * 65)

        for tag_a, tag_b in combinations(tags, 2):
            matched, summary = compare_palettes(
                results[tag_a],
                results[tag_b],
                tag_a,
                tag_b,
                outdir,
            )
            comparisons[f"{tag_a}_مع_{tag_b}"] = {
                "matched": matched,
                "summary": summary,
            }
            print(ar(f"اكتملت مقارنة {tag_a} مع {tag_b}."))
            display(matched)
            display(pd.DataFrame([summary]))
    else:
        print(ar("أُدخلت صورة واحدة؛ تم تنفيذ التحليل الفردي دون مقارنة بين الصور."))

    run_summary = {
        "عدد_الصور": len(results),
        "الصور_المحللة": tags,
        "عدد_مقارنات_الباليت": len(comparisons),
        "مجلد_النتائج": str(outdir),
        "تنبيه": (
            "لا تثبت صورة منفردة حدوث بهتان تاريخي، ولا يحدد التحليل الرقمي "
            "نوع الصبغة الكيميائي أو أصالة القطعة."
        ),
    }

    with open(outdir / "ملخص_تشغيل_المشروع.json", "w", encoding="utf-8") as file:
        json.dump(json_safe(run_summary), file, ensure_ascii=False, indent=2, allow_nan=False)

    print("\n" + "=" * 65)
    print(ar("اكتمل التحليل."))
    print(ar(f"تم حفظ النتائج والرسوم في: {outdir}"))
    print(ar("تنبيه علمي: المؤشرات اللونية لا تثبت وحدها حدوث بهتان تاريخي أو تحدد نوع الصبغة الكيميائي."))
    print("=" * 65)

    return results, comparisons
