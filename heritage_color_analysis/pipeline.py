# -*- coding: utf-8 -*-
"""تحليل صورة واحدة وإنتاج مخرجاتها ومقارنة الباليت بين الصور."""

import json
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
from PIL import Image
from scipy.optimize import linear_sum_assignment
from skimage.color import deltaE_ciede2000

from .image_processing import read_image
from .color_analysis import (
    extract_palette, pairwise_contrast, dominance, rgb_to_hex
)
from .spatial_analysis import get_spatial_data
from .visualizations import (
    plot_original_and_quantized,
    plot_main_palette,
    plot_color_properties,
    plot_zone_palettes,
    plot_spatial_grid,
    plot_contrast,
    plot_background_contrast,
    plot_chroma_screen,
)
from .config import LOW_CHROMA_LIMIT, COMPARE_AS_SAME_OBJECT

def json_safe(value):
    """تحويل قيم NumPy وNaN إلى قيم متوافقة مع JSON."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value

def analyze_prepared_image(original_rgb, enhanced_rgb, foreground, meta, tag, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # استخراج الألوان من الأصلية، لا من النسخة المحسّنة.
    palette, labels, centers_rgb, lab = extract_palette(original_rgb, foreground)

    spatial, grid = get_spatial_data(labels, foreground, palette)
    contrast = pairwise_contrast(palette)
    dom = dominance(palette)

    # إنشاء خريطة الألوان المجمعة مع إبقاء الخلفية كما هي.
    color_map = original_rgb.copy()
    for i, color in enumerate(centers_rgb):
        color_map[labels == i] = np.clip(color, 0, 255).astype(np.uint8)

    # حفظ الصور الأساسية.
    Image.fromarray(original_rgb).save(output_dir / f"{tag}_الصورة_الأصلية.png")
    Image.fromarray(enhanced_rgb).save(output_dir / f"{tag}_الصورة_المحسنة_مرة_واحدة.png")
    Image.fromarray(color_map).save(output_dir / f"{tag}_خريطة_تصنيف_الألوان.png")
    Image.fromarray((foreground * 255).astype(np.uint8)).save(
        output_dir / f"{tag}_قناع_القطعة.png"
    )

    # الرسوم المعتمدة.
    plot_original_and_quantized(
        original_rgb,
        color_map,
        f"الصورة الأصلية وتجميع ألوانها — {tag}",
        output_dir / f"{tag}_الأصل_وتجميع_الألوان.png",
    )
    plot_main_palette(
        palette,
        f"لوحة الألوان الرئيسية — {tag}",
        output_dir / f"{tag}_لوحة_الألوان.png",
    )
    plot_color_properties(
        palette,
        f"خصائص كل لون — {tag}",
        output_dir / f"{tag}_خصائص_الألوان.png",
    )
    plot_zone_palettes(
        spatial,
        palette,
        f"توزيع الألوان حسب مناطق القطعة — {tag}",
        output_dir / f"{tag}_توزيع_المناطق.png",
    )
    plot_spatial_grid(
        grid,
        f"الخريطة المكانية للألوان — {tag}",
        output_dir / f"{tag}_الخريطة_المكانية.png",
    )
    plot_contrast(
        palette,
        contrast,
        dom,
        f"التباين والسيطرة اللونية — {tag}",
        output_dir / f"{tag}_التباين_والسيطرة.png",
    )
    plot_background_contrast(
        original_rgb,
        foreground,
        lab,
        f"القطعة والخلفية — {tag}",
        output_dir / f"{tag}_القطعة_والخلفية.png",
    )
    plot_chroma_screen(
        original_rgb,
        foreground,
        lab,
        f"فحص التشبع والبهتان — {tag}",
        output_dir / f"{tag}_مؤشرات_البهتان.png",
    )

    # حفظ الجداول.
    palette.to_csv(
        output_dir / f"{tag}_بيانات_لوحة_الألوان.csv",
        index=False,
        encoding="utf-8-sig",
    )
    spatial.to_csv(
        output_dir / f"{tag}_بيانات_التوزيع_المكاني.csv",
        index=False,
        encoding="utf-8-sig",
    )
    grid.to_csv(
        output_dir / f"{tag}_بيانات_الشبكة_المكانية.csv",
        index=False,
        encoding="utf-8-sig",
    )
    contrast.to_csv(
        output_dir / f"{tag}_بيانات_التباين.csv",
        index=False,
        encoding="utf-8-sig",
    )

    report = {
        "البيانات_الوصفية": meta,
        "عدد_الألوان_المستخرجة": int(len(palette)),
        "لوحة_الألوان": palette.to_dict("records"),
        "التوزيع_المكاني": spatial.to_dict("records"),
        "الشبكة_المكانية": grid.to_dict("records"),
        "التباين_اللوني": contrast.to_dict("records"),
        "السيطرة_والتنوع": dom,
        "فحص_التشبع": {
            "نسبة_البكسلات_منخفضة_التشبع": float(
                np.mean(
                    np.hypot(lab[..., 1], lab[..., 2])[foreground]
                    < LOW_CHROMA_LIMIT
                ) * 100
            ),
            "حد_التشبع": LOW_CHROMA_LIMIT,
            "تنبيه": (
                "هذه مؤشرات لونية وصفية؛ الصورة الواحدة لا تثبت حدوث بهتان تاريخي "
                "ولا تحدد نوع الصبغة الكيميائي."
            ),
        },
    }

    with open(output_dir / f"{tag}_تقرير_التحليل.json", "w", encoding="utf-8") as file:
        json.dump(json_safe(report), file, ensure_ascii=False, indent=2, allow_nan=False)

    return {
        "rgb": original_rgb,
        "enhanced_rgb": enhanced_rgb,
        "foreground": foreground,
        "lab": lab,
        "palette": palette,
        "labels": labels,
        "centers_rgb": centers_rgb,
        "spatial": spatial,
        "grid": grid,
        "contrast": contrast,
        "dominance": dom,
        "report": report,
    }

def compare_palettes(result_a, result_b, tag_a, tag_b, output_dir):
    palette_a = result_a["palette"].reset_index(drop=True)
    palette_b = result_b["palette"].reset_index(drop=True)

    lab_a = palette_a[[
        "الإضاءة_المدركة",
        "المحور_أحمر_أخضر",
        "المحور_أصفر_أزرق",
    ]].to_numpy(dtype=float)
    lab_b = palette_b[[
        "الإضاءة_المدركة",
        "المحور_أحمر_أخضر",
        "المحور_أصفر_أزرق",
    ]].to_numpy(dtype=float)

    cost = np.zeros((len(lab_a), len(lab_b)), dtype=float)
    for i in range(len(lab_a)):
        for j in range(len(lab_b)):
            cost[i, j] = float(deltaE_ciede2000(lab_a[i], lab_b[j]))

    row_indices, col_indices = linear_sum_assignment(cost)
    matched_rows = []

    for i, j in zip(row_indices, col_indices):
        row_a = palette_a.iloc[i]
        row_b = palette_b.iloc[j]
        matched_rows.append({
            "لون_الصورة_الأولى": row_a["اللون"],
            "نسبة_اللون_في_الصورة_الأولى": float(row_a["النسبة_المئوية"]),
            "لون_الصورة_الثانية": row_b["اللون"],
            "نسبة_اللون_في_الصورة_الثانية": float(row_b["النسبة_المئوية"]),
            "فرق_الألوان_CIEDE2000": float(cost[i, j]),
            "فرق_النسب_المئوية": float(
                abs(row_a["النسبة_المئوية"] - row_b["النسبة_المئوية"])
            ),
        })

    matched = pd.DataFrame(matched_rows)
    distances = matched["فرق_الألوان_CIEDE2000"].to_numpy(dtype=float)
    summary = {
        "الصورة_الأولى": tag_a,
        "الصورة_الثانية": tag_b,
        "عدد_الألوان_المتطابقة_حسابيًا": int(len(matched)),
        "متوسط_فرق_الألوان_CIEDE2000": float(np.mean(distances)),
        "وسيط_فرق_الألوان_CIEDE2000": float(np.median(distances)),
        "أكبر_فرق_لوني": float(np.max(distances)),
        "ملاحظة_منهجية": (
            "المطابقة تربط كل لون بأقرب نظير ضمن المطابقة الهنغارية؛ "
            "وهي مقارنة وصفية للباليت وليست إثباتًا للأصالة أو التطابق التاريخي."
        ),
        "مقارنة_صور_القطعة_نفسها_مفعلة": bool(COMPARE_AS_SAME_OBJECT),
    }

    output_dir = Path(output_dir)
    matched.to_csv(
        output_dir / f"مقارنة_{tag_a}_مع_{tag_b}.csv",
        index=False,
        encoding="utf-8-sig",
    )
    with open(
        output_dir / f"ملخص_مقارنة_{tag_a}_مع_{tag_b}.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(json_safe(summary), file, ensure_ascii=False, indent=2, allow_nan=False)

    return matched, summary


def analyze_one(path, tag, output_dir, polygon_points=None):
    """تحليل ملف صورة؛ يستخدم اختيار Matplotlib في Kaggle أو نقاط الويب عند تمريرها."""
    original_rgb, enhanced_rgb, foreground, meta = read_image(
        path,
        polygon_points=polygon_points,
    )
    return analyze_prepared_image(
        original_rgb,
        enhanced_rgb,
        foreground,
        meta,
        tag,
        output_dir,
    )
