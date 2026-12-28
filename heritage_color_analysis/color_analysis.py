# -*- coding: utf-8 -*-
"""استخراج الخصائص والباليت اللونية وقياسات التباين."""

import numpy as np
import warnings
import pandas as pd

from sklearn.cluster import MiniBatchKMeans
from skimage.color import rgb2lab, lab2rgb, deltaE_ciede2000

from .config import NUMBER_OF_COLORS, SAMPLE_PIXELS, RANDOM_STATE

def rgb_to_hex(rgb):
    vals = np.clip(np.rint(rgb), 0, 255).astype(int)
    return "#{:02X}{:02X}{:02X}".format(*vals)

def rgb_luminance(rgb):
    x = np.asarray(rgb, dtype=float) / 255.0
    x = np.where(
        x <= 0.04045,
        x / 12.92,
        ((x + 0.055) / 1.055) ** 2.4,
    )
    return float(0.2126 * x[0] + 0.7152 * x[1] + 0.0722 * x[2])

def extract_palette(rgb, foreground):
    lab = rgb2lab(rgb.astype(np.float32) / 255.0)
    pixels = lab[foreground]

    if len(pixels) == 0:
        raise ValueError("لا توجد بكسلات صالحة داخل القناع.")

    rng = np.random.default_rng(RANDOM_STATE)
    sample = pixels[
        rng.choice(
            len(pixels),
            min(SAMPLE_PIXELS, len(pixels)),
            replace=False,
        )
    ]

    unique_count = len(np.unique(np.round(sample, 2), axis=0))
    k = max(1, min(NUMBER_OF_COLORS, unique_count, len(sample)))

    if k < NUMBER_OF_COLORS:
        warnings.warn(
            f"تحتوي العينة على {unique_count} قيمة لونية مميزة فقط؛ "
            f"سيتم استخراج {k} مجموعات بدلًا من {NUMBER_OF_COLORS}."
        )

    model = MiniBatchKMeans(
        n_clusters=k,
        random_state=RANDOM_STATE,
        batch_size=4096,
        n_init=5,
        max_iter=250,
    )
    model.fit(sample)

    flat_idx = np.flatnonzero(foreground.ravel())
    flat_lab = lab.reshape(-1, 3)
    assigned = np.empty(len(flat_idx), dtype=np.int16)

    for start in range(0, len(flat_idx), 100000):
        ids = flat_idx[start:start + 100000]
        assigned[start:start + len(ids)] = model.predict(flat_lab[ids])

    counts = np.bincount(assigned, minlength=k)
    order = np.argsort(counts)[::-1]
    centers_lab = model.cluster_centers_[order]
    counts = counts[order]

    old_to_new = np.empty(k, dtype=int)
    old_to_new[order] = np.arange(k)

    labels = np.full(foreground.shape, -1, dtype=np.int16)
    labels.ravel()[flat_idx] = old_to_new[assigned]

    centers_rgb = np.clip(
        lab2rgb(centers_lab.reshape(1, k, 3))[0] * 255,
        0,
        255,
    )

    rows = []
    for i, (labc, rgbc) in enumerate(zip(centers_lab, centers_rgb)):
        r, g, b = rgbc / 255.0
        mx, mn = max(r, g, b), min(r, g, b)
        delta = mx - mn

        if delta == 0:
            hue = 0.0
        elif mx == r:
            hue = 60 * ((g - b) / delta % 6)
        elif mx == g:
            hue = 60 * ((b - r) / delta + 2)
        else:
            hue = 60 * ((r - g) / delta + 4)

        saturation = 0.0 if mx == 0 else delta / mx
        chroma = float(np.hypot(labc[1], labc[2]))
        lch_hue = (
            float((np.degrees(np.arctan2(labc[2], labc[1])) + 360) % 360)
            if chroma > 1e-9
            else 0.0
        )

        rows.append({
            "ترتيب_اللون": i + 1,
            "اللون": rgb_to_hex(rgbc),
            "النسبة_المئوية": float(counts[i] / counts.sum() * 100),
            "درجة_الصبغة": float(hue),
            "التشبع": float(saturation * 100),
            "السطوع": float(mx * 100),
            "الإضاءة_المدركة": float(labc[0]),
            "قوة_اللون_الإدراكية": chroma,
            "زاوية_اللون": lch_hue,
            "المحور_أحمر_أخضر": float(labc[1]),
            "المحور_أصفر_أزرق": float(labc[2]),
            "أحمر": float(rgbc[0]),
            "أخضر": float(rgbc[1]),
            "أزرق": float(rgbc[2]),
        })

    return pd.DataFrame(rows), labels, centers_rgb, lab

def pairwise_contrast(palette):
    rows = []

    lab_values = palette[[
        "الإضاءة_المدركة",
        "المحور_أحمر_أخضر",
        "المحور_أصفر_أزرق",
    ]].to_numpy(dtype=float)

    for i in range(len(palette)):
        for j in range(i + 1, len(palette)):
            delta_e = float(deltaE_ciede2000(lab_values[i], lab_values[j]))

            color1 = palette.iloc[i]
            color2 = palette.iloc[j]

            lum1 = rgb_luminance([color1["أحمر"], color1["أخضر"], color1["أزرق"]])
            lum2 = rgb_luminance([color2["أحمر"], color2["أخضر"], color2["أزرق"]])
            luminance_ratio = (max(lum1, lum2) + 0.05) / (min(lum1, lum2) + 0.05)

            # فرق زاوية الصبغة من محوري a* وb* في LAB.
            a1, b1 = lab_values[i, 1], lab_values[i, 2]
            a2, b2 = lab_values[j, 1], lab_values[j, 2]
            chroma1 = np.hypot(a1, b1)
            chroma2 = np.hypot(a2, b2)

            if chroma1 > 1e-8 and chroma2 > 1e-8:
                hue1 = np.degrees(np.arctan2(b1, a1)) % 360
                hue2 = np.degrees(np.arctan2(b2, a2)) % 360
                hue_difference = abs(hue1 - hue2)
                hue_difference = min(hue_difference, 360 - hue_difference)
            else:
                hue_difference = np.nan

            rows.append({
                "فهرس_اللون_الأول": i + 1,
                "فهرس_اللون_الثاني": j + 1,
                "اللون_الأول": color1["اللون"],
                "اللون_الثاني": color2["اللون"],
                "فرق_الألوان": delta_e,
                "تباين_الإضاءة": float(luminance_ratio),
                "فرق_زاوية_الصبغة": float(hue_difference) if np.isfinite(hue_difference) else np.nan,
            })

    return pd.DataFrame(rows)

def dominance(palette):
    p = palette["النسبة_المئوية"].to_numpy(dtype=float) / 100.0
    p = p[p > 0]

    if len(p) == 0:
        raise ValueError("لا توجد نسب لونية صالحة لحساب التنوع.")

    entropy = -float(np.sum(p * np.log(p + 1e-12)))
    normalized_entropy = entropy / np.log(len(p)) if len(p) > 1 else 0.0

    return {
        "سيطرة_اللون_الأول": float(p[0] * 100),
        "سيطرة_أول_لونين": float(p[:2].sum() * 100),
        "مؤشر_تركيز_الألوان": float(np.sum(p * p)),
        "تنوع_الألوان": float(normalized_entropy),
    }
