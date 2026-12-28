# -*- coding: utf-8 -*-
"""تحليل صورة واحدة وإنتاج مخرجاتها ومقارنة الباليت بين الصور."""

from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from skimage.color import deltaE_ciede2000

from .image_processing import read_image
from .color_analysis import (
    extract_palette, pairwise_contrast, dominance, rgb_to_hex
)
from .spatial_analysis import get_spatial_data
from .visualizations import (
    plot_palette_identity_board,
    plot_spatial_distribution_board,
    plot_color_relationship_board,
    plot_palette_comparison,
)
from .config import LOW_CHROMA_LIMIT, COMPARE_AS_SAME_OBJECT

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

    # النتيجة النهائية ثلاث لوحات متكاملة فقط، لا صور خام أو رسوم منفصلة.
    plot_palette_identity_board(
        original_rgb, color_map, foreground, palette, dom,
        tag, output_dir / f"{tag}_لوحة_التكوين_اللوني.png",
    )
    plot_spatial_distribution_board(
        original_rgb, foreground, lab, spatial, grid,
        tag, output_dir / f"{tag}_لوحة_التوزيع_المكاني.png",
    )
    plot_color_relationship_board(
        palette, contrast, tag,
        output_dir / f"{tag}_لوحة_خصائص_الألوان_والتباين.png",
    )

    # جميع المخرجات المحفوظة صور مرئية فقط؛ لا تُنشأ جداول CSV أو تقارير JSON.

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
    plot_palette_comparison(
        matched,
        summary,
        tag_a,
        tag_b,
        output_dir / f"مقارنة_{tag_a}_مع_{tag_b}_لوحة_مرئية.png",
    )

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
