# -*- coding: utf-8 -*-
"""تحليل توزيع الألوان مكانيًا داخل القطعة."""

import numpy as np
import pandas as pd

from .config import GRID_ROWS, GRID_COLUMNS

def zone_masks(shape):
    h, w = shape
    y, x = np.mgrid[0:h, 0:w]

    return {
        "الجزء العلوي": y < h * 0.5,
        "الجزء السفلي": y >= h * 0.5,
        "المركز": (
            (x >= w * 0.3) & (x < w * 0.7) &
            (y >= h * 0.3) & (y < h * 0.7)
        ),
        "الأطراف": (
            (x < w * 0.15) | (x >= w * 0.85) |
            (y < h * 0.15) | (y >= h * 0.85)
        ),
        "الجانب الأيسر": x < w * 0.5,
        "الجانب الأيمن": x >= w * 0.5,
    }

def get_spatial_data(labels, foreground, palette):
    records = []
    grid_records = []

    for zone, zone_mask in zone_masks(labels.shape).items():
        valid = foreground & zone_mask
        if valid.sum() == 0:
            continue

        counts = np.bincount(labels[valid], minlength=len(palette))
        for i, count in enumerate(counts):
            records.append({
                "المنطقة": zone,
                "اللون": palette.iloc[i]["اللون"],
                "النسبة_داخل_المنطقة": float(count / valid.sum() * 100),
            })

    h, w = labels.shape
    for rr in range(GRID_ROWS):
        for cc in range(GRID_COLUMNS):
            y0 = round(rr * h / GRID_ROWS)
            y1 = round((rr + 1) * h / GRID_ROWS)
            x0 = round(cc * w / GRID_COLUMNS)
            x1 = round((cc + 1) * w / GRID_COLUMNS)

            valid = foreground[y0:y1, x0:x1]
            if valid.sum() == 0:
                continue

            vals = labels[y0:y1, x0:x1][valid]
            counts = np.bincount(vals, minlength=len(palette))
            winner = int(np.argmax(counts))

            grid_records.append({
                "صف": rr + 1,
                "عمود": cc + 1,
                "اللون_الغالب": palette.iloc[winner]["اللون"],
                "نسبته": float(counts[winner] / len(vals) * 100),
            })

    return pd.DataFrame(records), pd.DataFrame(grid_records)
