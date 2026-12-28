# -*- coding: utf-8 -*-
"""المشغّل الرئيسي: يعرض نتائج التحليل في لوحات وصور فقط."""

from pathlib import Path
from itertools import combinations

from .config import OUTPUT_DIR, get_image_paths
from .pipeline import analyze_one, compare_palettes


def main():
    outdir = Path(OUTPUT_DIR)
    outdir.mkdir(parents=True, exist_ok=True)

    image_paths = get_image_paths()
    if not image_paths:
        raise ValueError("أضف صورة واحدة على الأقل في إعدادات المشروع.")

    results = {}
    tags = []

    for index, image_path in enumerate(image_paths, start=1):
        tag = f"الصورة_{index}"
        tags.append(tag)
        results[tag] = analyze_one(image_path, tag, outdir)

    comparisons = {}
    if len(tags) >= 2:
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

    # دوال الرسم تعرض اللوحات مباشرة داخل الدفتر وتحفظها PNG.
    # لا يتم إنشاء جداول عرض أو ملفات CSV/JSON.
    return results, comparisons
