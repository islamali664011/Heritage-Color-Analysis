# -*- coding: utf-8 -*-
"""إنشاء الرسوم والخرائط الخاصة بتحليل ألوان التراث."""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.patches import Rectangle
from PIL import Image
from skimage.color import deltaE_ciede2000
from IPython.display import display

from .arabic_utils import ar
from .color_analysis import rgb_to_hex, rgb_luminance
from .spatial_analysis import zone_masks
from .config import GRID_ROWS, GRID_COLUMNS, LOW_CHROMA_LIMIT

def save_figure(fig, path, dpi=180):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(
        path,
        dpi=dpi,
        bbox_inches="tight",
        facecolor="white",
    )
    display(fig)
    plt.close(fig)

def plot_main_palette(palette, title, out):
    n = len(palette)
    fig, ax = plt.subplots(figsize=(max(11, n * 1.15), 4.2))
    x = 0.0

    for _, row in palette.iterrows():
        width = row["النسبة_المئوية"] / 100.0
        ax.add_patch(Rectangle((x, 0.35), width, 0.48, color=row["اللون"]))

        if width > 0.055:
            ax.text(
                x + width / 2,
                0.59,
                f'{row["النسبة_المئوية"]:.1f}',
                ha="center",
                va="center",
                fontsize=9,
                color="white" if row["الإضاءة_المدركة"] < 55 else "black",
                fontweight="bold",
            )

        ax.text(
            x + width / 2,
            0.22,
            ar(f'لون {int(row["ترتيب_اللون"])}'),
            ha="center",
            va="center",
            fontsize=8,
            rotation=45,
        )
        x += width

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title(ar(title + " — الأرقام تمثل نسبًا مئوية"), fontsize=16, pad=12)
    save_figure(fig, out)

def plot_color_properties(palette, title, out):
    """لوحة مصورة لخصائص جميع الألوان؛ كل القيم مطبوعة داخل بطاقات لونية."""
    import math

    count = len(palette)
    columns = 4
    rows = math.ceil(count / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(18, rows * 3.25), squeeze=False)
    fig.patch.set_facecolor("#F4F1EB")

    metrics = [
        ("الصبغة", "درجة_الصبغة", 360, "°"),
        ("التشبع", "التشبع", 100, "%"),
        ("السطوع", "السطوع", 100, "%"),
        ("الإضاءة L*", "الإضاءة_المدركة", 100, ""),
        ("قوة اللون", "قوة_اللون_الإدراكية", 130, ""),
    ]

    for index, ax in enumerate(axes.flat):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        ax.set_facecolor("#F4F1EB")
        if index >= count:
            continue

        row = palette.iloc[index]
        color = row["اللون"]
        ax.add_patch(Rectangle(
            (0.015, 0.02), 0.97, 0.96,
            transform=ax.transAxes, facecolor="white",
            edgecolor="#DED8CE", linewidth=1.1,
        ))
        ax.add_patch(Rectangle(
            (0.045, 0.69), 0.19, 0.22,
            transform=ax.transAxes, facecolor=color,
        ))
        text_color = "white" if rgb_luminance([
            row["أحمر"], row["أخضر"], row["أزرق"]
        ]) < 0.42 else "#182A34"
        ax.text(
            0.27, 0.84, ar(f'لون {index + 1:02d}'),
            transform=ax.transAxes, ha="left", va="center",
            fontsize=11, fontweight="bold", color="#203641",
        )
        ax.text(
            0.27, 0.73, color,
            transform=ax.transAxes, ha="left", va="center",
            fontsize=10, family="monospace", color="#53636A",
        )
        ax.text(
            0.045, 0.61,
            ar(f'النسبة {row["النسبة_المئوية"]:.2f}%'),
            transform=ax.transAxes, ha="left", va="center",
            fontsize=10, fontweight="bold", color="#203641",
        )
        ax.text(
            0.045, 0.53,
            ar(
                f'RGB  {int(round(row["أحمر"]))} · '
                f'{int(round(row["أخضر"]))} · {int(round(row["أزرق"]))}'
            ),
            transform=ax.transAxes, ha="left", va="center",
            fontsize=8.5, color="#596970",
        )

        for metric_index, (label, key, scale, suffix) in enumerate(metrics):
            y = 0.43 - metric_index * 0.078
            value = float(row[key])
            fraction = float(np.clip(value / scale, 0, 1))
            ax.text(
                0.045, y + 0.019, ar(label),
                transform=ax.transAxes, ha="left", va="center",
                fontsize=8, color="#53636A",
            )
            ax.add_patch(Rectangle(
                (0.36, y), 0.43, 0.036,
                transform=ax.transAxes, facecolor="#E9E6E0",
            ))
            ax.add_patch(Rectangle(
                (0.36, y), 0.43 * fraction, 0.036,
                transform=ax.transAxes, facecolor=color,
            ))
            ax.text(
                0.94, y + 0.018,
                ar(f"{value:.1f}{suffix}"),
                transform=ax.transAxes, ha="right", va="center",
                fontsize=8, color="#203641", fontweight="bold",
            )

    fig.suptitle(ar(title), fontsize=18, fontweight="bold", color="#203641", y=0.995)
    fig.subplots_adjust(top=0.96, hspace=0.12, wspace=0.08)
    save_figure(fig, out)


def plot_zone_palettes(spatial, palette, title, out):
    zones = list(zone_masks((100, 100)).keys())
    fig, axes = plt.subplots(
        len(zones),
        1,
        figsize=(13, 1.25 * len(zones)),
        squeeze=False,
    )

    for ax, zone in zip(axes[:, 0], zones):
        sub = spatial[spatial["المنطقة"] == zone]
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 1)
        ax.axis("off")
        left = 0.0

        for _, row in sub.iterrows():
            value = row["النسبة_داخل_المنطقة"]
            ax.barh(0.45, value, left=left, height=0.52, color=row["اللون"])

            if value > 8:
                ax.text(
                    left + value / 2,
                    0.45,
                    f"{value:.0f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white",
                    fontweight="bold",
                )
            left += value

        ax.text(
            101, 0.45, ar(zone),
            ha="left",
            va="center",
            fontsize=10,
            clip_on=False,
        )

    fig.suptitle(ar(title + " — الأرقام تمثل نسبًا مئوية"), fontsize=15)
    save_figure(fig, out)

def plot_spatial_grid(grid_df, title, out):
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.set_xlim(0, GRID_COLUMNS)
    ax.set_ylim(0, GRID_ROWS)
    ax.invert_yaxis()
    ax.set_aspect("equal")

    for _, row in grid_df.iterrows():
        rr = int(row["صف"]) - 1
        cc = int(row["عمود"]) - 1
        color = row["اللون_الغالب"]

        ax.add_patch(Rectangle(
            (cc, rr), 1, 1,
            facecolor=color,
            edgecolor="white",
            linewidth=3,
        ))

        rgb = tuple(int(color[i:i + 2], 16) for i in (1, 3, 5))
        text_color = "white" if rgb_luminance(rgb) < 0.38 else "black"
        ax.text(
            cc + 0.5,
            rr + 0.5,
            f'{row["نسبته"]:.0f}',
            ha="center",
            va="center",
            fontsize=11,
            color=text_color,
            fontweight="bold",
        )

    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(ar(title + " — الأرقام تمثل نسبًا مئوية"), fontsize=15)
    save_figure(fig, out)

def plot_contrast(palette, contrast_df, dom, title, out):
    n = len(palette)
    de = np.zeros((n, n), dtype=float)
    hue = np.full((n, n), np.nan, dtype=float)
    light = np.ones((n, n), dtype=float)

    for _, row in contrast_df.iterrows():
        i = int(row["فهرس_اللون_الأول"]) - 1
        j = int(row["فهرس_اللون_الثاني"]) - 1
        de[i, j] = de[j, i] = row["فرق_الألوان"]
        hue[i, j] = hue[j, i] = row["فرق_زاوية_الصبغة"]
        light[i, j] = light[j, i] = row["تباين_الإضاءة"]

    np.fill_diagonal(hue, 0)

    fig, axes = plt.subplots(2, 2, figsize=(15, max(8, n * 0.8)))
    panels = [
        (de, "magma", "فرق الألوان الإدراكي"),
        (hue, "twilight", "الفصل بين زوايا الصبغة"),
        (light, "viridis", "تباين الإضاءة"),
    ]

    for ax, (matrix, cmap, label) in zip(
        [axes[0, 0], axes[0, 1], axes[1, 0]],
        panels,
    ):
        im = ax.imshow(matrix, cmap=cmap)
        ax.set_title(ar(label))
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        tick_labels = [ar(f"لون {i + 1}") for i in range(n)]
        ax.set_xticklabels(tick_labels, rotation=45, ha="right", fontsize=7)
        ax.set_yticklabels(tick_labels, fontsize=7)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax = axes[1, 1]
    first = dom["سيطرة_اللون_الأول"]
    second = max(0.0, dom["سيطرة_أول_لونين"] - first)
    rest = max(0.0, 100.0 - first - second)

    values = [first, second, rest]
    labels = ["اللون الأول", "اللون الثاني", "بقية الألوان"]
    colors = [
        palette.iloc[0]["اللون"],
        palette.iloc[1]["اللون"] if n > 1 else "#BBBBBB",
        "#D9D9D9",
    ]

    left = 0.0
    for value, label, color in zip(values, labels, colors):
        ax.barh(1, value, left=left, color=color, label=ar(label))
        left += value

    ax.set_xlim(0, 100)
    ax.set_yticks([])
    ax.set_xlabel(ar("نسبة مساحة الصورة"))
    ax.set_title(ar("سيطرة الألوان"))
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, -0.25),
        ncol=1,
        frameon=False,
    )

    fig.suptitle(ar(title), fontsize=15)
    save_figure(fig, out)

def plot_background_contrast(rgb, foreground, lab, title, out):
    background = ~foreground
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))

    axes[0].imshow(rgb)
    background_overlay = np.ma.masked_where(
        foreground,
        np.ones_like(foreground, dtype=np.uint8),
    )
    axes[0].imshow(background_overlay, cmap="Reds", alpha=0.35)
    axes[0].axis("off")
    axes[0].set_title(ar("قناع القطعة والخلفية"))

    axes[1].set_xlim(0, 1)
    axes[1].set_ylim(0, 1)
    axes[1].axis("off")

    if background.sum() > 10:
        fg_rgb = np.median(rgb[foreground], axis=0).astype(int)
        bg_rgb = np.median(rgb[background], axis=0).astype(int)

        axes[1].add_patch(Rectangle((0, 0.15), 0.5, 0.65, color=rgb_to_hex(fg_rgb)))
        axes[1].add_patch(Rectangle((0.5, 0.15), 0.5, 0.65, color=rgb_to_hex(bg_rgb)))

        delta = float(deltaE_ciede2000(
            np.median(lab[foreground], axis=0),
            np.median(lab[background], axis=0),
        ))
        axes[1].text(
            0.5,
            0.05,
            ar(f"فرق اللون بين القطعة والخلفية: {delta:.1f}"),
            ha="center",
            transform=axes[1].transAxes,
        )
        axes[1].set_title(ar("لوحة لون القطعة مقابل الخلفية"))
    else:
        axes[1].text(
            0.5, 0.5,
            ar("لا توجد خلفية منفصلة لقياس التباين"),
            ha="center",
            va="center",
        )

    fig.suptitle(ar(title), fontsize=14)
    save_figure(fig, out)

def plot_chroma_screen(rgb, foreground, lab, title, out):
    chroma = np.hypot(lab[..., 1], lab[..., 2])
    masked = np.where(foreground, chroma, np.nan)
    values = chroma[foreground]

    bins = [
        values < LOW_CHROMA_LIMIT,
        (values >= LOW_CHROMA_LIMIT) & (values < 35),
        values >= 35,
    ]
    names = ["تشبع منخفض", "تشبع متوسط", "تشبع مرتفع"]
    swatches = []

    foreground_pixels = rgb[foreground]
    for selected in bins:
        pixels = foreground_pixels[selected]
        swatches.append(
            np.median(pixels, axis=0).astype(int)
            if len(pixels)
            else np.array([180, 180, 180])
        )

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(13, 5),
        gridspec_kw={"width_ratios": [1.3, 1]},
    )

    im = ax1.imshow(masked, cmap="viridis")
    ax1.axis("off")
    ax1.set_title(ar("خريطة التشبع اللوني"))
    fig.colorbar(
        im,
        ax=ax1,
        fraction=0.046,
        pad=0.04,
        label=ar("قيمة التشبع الإدراكي"),
    )

    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.axis("off")

    for i, (name, selected, color) in enumerate(zip(names, bins, swatches)):
        y = 0.78 - i * 0.29
        ax2.add_patch(Rectangle((0.05, y), 0.34, 0.19, color=rgb_to_hex(color)))
        percentage = float(np.mean(selected) * 100)
        ax2.text(0.45, y + 0.12, ar(name), va="center", fontsize=11)
        ax2.text(0.45, y + 0.03, ar(f"{percentage:.1f} بالمئة"), va="center", fontsize=10)

    fig.suptitle(
        ar(title + " — مؤشرات فحص وليست إثباتًا للبهتان"),
        fontsize=14,
    )
    save_figure(fig, out)

def plot_original_and_quantized(rgb, color_map, title, out):
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    axes[0].imshow(rgb)
    axes[0].set_title(ar("الصورة الأصلية"))
    axes[0].axis("off")

    axes[1].imshow(color_map)
    axes[1].set_title(ar("الصورة بعد تجميع الألوان"))
    axes[1].axis("off")

    fig.suptitle(ar(title), fontsize=14)
    save_figure(fig, out)


def plot_palette_comparison(matched, summary, tag_a, tag_b, out):
    """مقارنة بصرية بين أزواج الألوان المتقاربة دون جدول نصي."""
    import math

    count = len(matched)
    fig, ax = plt.subplots(figsize=(15, max(6, count * 0.48 + 2.5)))
    fig.patch.set_facecolor("#F4F1EB")
    ax.set_facecolor("#F4F1EB")
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.7, count + 2.2)
    ax.axis("off")

    ax.text(
        0.02, count + 1.75,
        ar(f"مقارنة الباليت: {tag_a}  ↔  {tag_b}"),
        fontsize=17, fontweight="bold", color="#203641",
    )
    avg = summary["متوسط_فرق_الألوان_CIEDE2000"]
    med = summary["وسيط_فرق_الألوان_CIEDE2000"]
    maxv = summary["أكبر_فرق_لوني"]
    ax.text(
        0.02, count + 1.25,
        ar(f"متوسط فرق اللون ΔE00: {avg:.2f}"),
        fontsize=10, color="#42565F",
    )
    ax.text(
        0.36, count + 1.25,
        ar(f"الوسيط: {med:.2f}"),
        fontsize=10, color="#42565F",
    )
    ax.text(
        0.58, count + 1.25,
        ar(f"أكبر فرق: {maxv:.2f}"),
        fontsize=10, color="#42565F",
    )
    ax.text(0.02, count + 0.78, ar("لون الصورة الأولى"), fontsize=9, color="#66757A")
    ax.text(0.37, count + 0.78, ar("لون الصورة الثانية"), fontsize=9, color="#66757A")
    ax.text(0.72, count + 0.78, ar("فرق اللون ΔE00"), fontsize=9, color="#66757A")

    for i, (_, row) in enumerate(matched.iterrows()):
        y = count - 1 - i
        ax.add_patch(Rectangle((0.02, y + 0.12), 0.12, 0.55, color=row["لون_الصورة_الأولى"]))
        ax.text(
            0.155, y + 0.39,
            ar(f'{row["لون_الصورة_الأولى"]} · {row["نسبة_اللون_في_الصورة_الأولى"]:.1f}%'),
            va="center", fontsize=8.5, color="#203641",
        )
        ax.add_patch(Rectangle((0.37, y + 0.12), 0.12, 0.55, color=row["لون_الصورة_الثانية"]))
        ax.text(
            0.505, y + 0.39,
            ar(f'{row["لون_الصورة_الثانية"]} · {row["نسبة_اللون_في_الصورة_الثانية"]:.1f}%'),
            va="center", fontsize=8.5, color="#203641",
        )

        delta = float(row["فرق_الألوان_CIEDE2000"])
        width = min(delta / 100.0, 1.0) * 0.15
        ax.add_patch(Rectangle((0.72, y + 0.27), 0.15, 0.16, color="#E5E0D7"))
        ax.add_patch(Rectangle((0.72, y + 0.27), width, 0.16, color="#A77B4D"))
        ax.text(
            0.91, y + 0.35, f"{delta:.2f}",
            va="center", ha="right", fontsize=9,
            color="#203641", fontweight="bold",
        )

    ax.text(
        0.02, -0.35,
        ar("المقارنة وصفية لدرجات اللون ونسب ظهوره، ولا تثبت تطابق القطعتين أو أصالتهما."),
        fontsize=8.5, color="#66757A",
    )
    fig.subplots_adjust(left=0.03, right=0.98, top=0.96, bottom=0.05)
    save_figure(fig, out)


