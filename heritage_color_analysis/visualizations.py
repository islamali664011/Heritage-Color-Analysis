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



# ============================================================
# لوحات النتائج المتكاملة — لا تُعرض بيانات التحليل خارج اللوحات
# ============================================================

def _masked_board_crops(rgb, quantized, foreground):
    ys, xs = np.where(foreground)
    if len(xs) == 0:
        raise ValueError("قناع القطعة فارغ ولا يمكن إنشاء لوحة.")
    h, w = foreground.shape
    pad_y = max(8, int((ys.max() - ys.min() + 1) * 0.06))
    pad_x = max(8, int((xs.max() - xs.min() + 1) * 0.06))
    y0 = max(0, int(ys.min()) - pad_y)
    y1 = min(h, int(ys.max()) + pad_y + 1)
    x0 = max(0, int(xs.min()) - pad_x)
    x1 = min(w, int(xs.max()) + pad_x + 1)

    mask_crop = foreground[y0:y1, x0:x1]
    original_crop = rgb[y0:y1, x0:x1]
    quantized_crop = quantized[y0:y1, x0:x1]
    paper = np.full_like(original_crop, 247)
    mapped = np.full_like(quantized_crop, 247)
    paper[mask_crop] = original_crop[mask_crop]
    mapped[mask_crop] = quantized_crop[mask_crop]
    return paper, mapped


def _board_header(fig, eyebrow, title, subtitle):
    fig.text(
        0.035, 0.975, ar(eyebrow),
        ha="left", va="top", fontsize=9,
        color="#A47C4E", fontweight="bold",
    )
    fig.text(
        0.035, 0.943, ar(title),
        ha="left", va="top", fontsize=22,
        color="#1D3540", fontweight="bold",
    )
    fig.text(
        0.035, 0.912, ar(subtitle),
        ha="left", va="top", fontsize=10,
        color="#68777A",
    )


def plot_palette_identity_board(rgb, color_map, foreground, palette, dominance_data, title, out):
    """لوحة التكوين: القطعة، النسخة المصنفة، الباليت، ونسب السيطرة اللونية."""
    original_crop, quantized_crop = _masked_board_crops(
        rgb, color_map, foreground
    )
    fig = plt.figure(figsize=(19, 13), facecolor="#F4F1EB")
    gs = fig.add_gridspec(
        3, 12,
        left=0.035, right=0.975, bottom=0.055, top=0.86,
        height_ratios=[1.15, 1.0, 0.68],
        hspace=0.32, wspace=0.26,
    )
    _board_header(
        fig, "HERITAGE COLOR ATLAS  /  BOARD 01",
        f"لوحة التكوين اللوني — {title}",
        "الصورة المحددة، إعادة توزيع ألوانها، والباليت المستخرجة بنسبها الفعلية",
    )

    ax_original = fig.add_subplot(gs[0:2, 0:3])
    ax_quantized = fig.add_subplot(gs[0:2, 3:6])
    for ax, image, label in [
        (ax_original, original_crop, "القطعة داخل حدود التحديد"),
        (ax_quantized, quantized_crop, "إعادة بناء القطعة بالألوان المستخرجة"),
    ]:
        ax.imshow(image)
        ax.set_title(ar(label), fontsize=11, color="#203641", pad=10, fontweight="bold")
        ax.axis("off")
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color("#D8D1C6")
            spine.set_linewidth(1.2)

    ax_palette = fig.add_subplot(gs[0, 6:12])
    ax_palette.set_facecolor("#FBFAF7")
    ax_palette.set_xlim(0, 4)
    ax_palette.set_ylim(0, 5)
    ax_palette.invert_yaxis()
    ax_palette.set_title(
        ar("الباليت الرئيسية — مساحة كل لون ونسبته"),
        loc="left", fontsize=12, color="#203641", pad=10, fontweight="bold",
    )
    ax_palette.axis("off")

    for index, (_, row) in enumerate(palette.iterrows()):
        col = index % 4
        rr = index // 4
        color = row["اللون"]
        ax_palette.add_patch(Rectangle(
            (col + 0.035, rr + 0.12), 0.28, 0.70,
            facecolor=color, edgecolor="#FFFFFF", linewidth=1.0,
        ))
        ax_palette.text(
            col + 0.37, rr + 0.58, color,
            ha="left", va="center", fontsize=8.5,
            color="#263B43", fontweight="bold",
        )
        ax_palette.text(
            col + 0.37, rr + 0.28,
            ar(f'{row["النسبة_المئوية"]:.1f}%'),
            ha="left", va="center", fontsize=8,
            color="#657477",
        )

    ax_stats = fig.add_subplot(gs[1, 6:12])
    ax_stats.set_facecolor("#FBFAF7")
    ax_stats.set_xlim(0, 3)
    ax_stats.set_ylim(0, 1)
    ax_stats.axis("off")
    cards = [
        ("سيطرة اللون الأول", dominance_data["سيطرة_اللون_الأول"], 100, "%"),
        ("سيطرة أول لونين", dominance_data["سيطرة_أول_لونين"], 100, "%"),
        ("تنوع الباليت", dominance_data["تنوع_الألوان"] * 100, 100, "%"),
    ]
    for i, (label, value, scale, suffix) in enumerate(cards):
        left = i + 0.07
        ax_stats.add_patch(Rectangle(
            (left, 0.12), 0.86, 0.76,
            facecolor="#F1EEE7", edgecolor="#E0D9CE",
        ))
        ax_stats.text(
            left + 0.06, 0.72, ar(label),
            ha="left", va="center", fontsize=9, color="#68777A",
        )
        ax_stats.text(
            left + 0.06, 0.47, f"{value:.1f}{suffix}",
            ha="left", va="center", fontsize=16,
            color="#203641", fontweight="bold",
        )
        ax_stats.add_patch(Rectangle(
            (left + 0.06, 0.27), 0.72, 0.075,
            facecolor="#DDD8CE", edgecolor="none",
        ))
        ax_stats.add_patch(Rectangle(
            (left + 0.06, 0.27), 0.72 * np.clip(value / scale, 0, 1), 0.075,
            facecolor="#A47C4E", edgecolor="none",
        ))

    ax_footer = fig.add_subplot(gs[2, :])
    ax_footer.axis("off")
    ax_footer.text(
        0.0, 0.65,
        ar(f"عدد درجات اللون المستخرجة: {len(palette)}"),
        transform=ax_footer.transAxes,
        fontsize=10, color="#52656A", fontweight="bold",
    )
    ax_footer.text(
        0.0, 0.25,
        ar("جميع النسب محسوبة من البكسلات الواقعة داخل مضلع القطعة، وليس من مساحة الخلفية."),
        transform=ax_footer.transAxes,
        fontsize=9, color="#788487",
    )
    save_figure(fig, out, dpi=200)


def plot_spatial_distribution_board(rgb, foreground, lab, spatial, grid_df, title, out):
    """لوحة التوزيع المكاني: شبكة 4×4، باليت المناطق، والقطعة مقابل الخلفية."""
    fig = plt.figure(figsize=(19, 13), facecolor="#F4F1EB")
    gs = fig.add_gridspec(
        2, 2,
        left=0.045, right=0.97, bottom=0.07, top=0.86,
        height_ratios=[1.05, 0.92],
        width_ratios=[0.9, 1.45],
        hspace=0.36, wspace=0.28,
    )
    _board_header(
        fig, "HERITAGE COLOR ATLAS  /  BOARD 02",
        f"لوحة التوزيع المكاني — {title}",
        "أين تتركز الألوان داخل القطعة، وكيف يتغير تركيبها بين المناطق",
    )

    ax_grid = fig.add_subplot(gs[0, 0])
    ax_grid.set_facecolor("#FBFAF7")
    ax_grid.set_xlim(0, 4)
    ax_grid.set_ylim(0, 4)
    ax_grid.invert_yaxis()
    ax_grid.set_aspect("equal")
    ax_grid.set_xticks([])
    ax_grid.set_yticks([])
    ax_grid.set_title(
        ar("الخريطة اللونية المكانية 4 × 4"),
        fontsize=12, color="#203641", pad=10, fontweight="bold",
    )
    for _, row in grid_df.iterrows():
        rr = int(row["صف"]) - 1
        cc = int(row["عمود"]) - 1
        color = row["اللون_الغالب"]
        rgb_color = tuple(int(color[i:i+2], 16) for i in (1, 3, 5))
        text_color = "white" if rgb_luminance(rgb_color) < 0.40 else "#182A34"
        ax_grid.add_patch(Rectangle(
            (cc, rr), 1, 1, facecolor=color,
            edgecolor="#F4F1EB", linewidth=3,
        ))
        ax_grid.text(
            cc + 0.5, rr + 0.5, f'{row["نسبته"]:.0f}%',
            ha="center", va="center", fontsize=10,
            color=text_color, fontweight="bold",
        )
    for spine in ax_grid.spines.values():
        spine.set_visible(False)

    ax_zones = fig.add_subplot(gs[0, 1])
    ax_zones.set_facecolor("#FBFAF7")
    zones = list(spatial["المنطقة"].drop_duplicates())
    ax_zones.set_xlim(-22, 105)
    ax_zones.set_ylim(-0.6, max(len(zones), 1) - 0.2)
    ax_zones.set_yticks([])
    ax_zones.set_xticks([0, 25, 50, 75, 100])
    ax_zones.set_xticklabels(["0", "25", "50", "75", "100"], fontsize=8, color="#778488")
    ax_zones.grid(axis="x", color="#E7E2D9", linewidth=0.8)
    ax_zones.set_axisbelow(True)
    ax_zones.set_title(
        ar("تغير الباليت بين مناطق القطعة"),
        fontsize=12, color="#203641", pad=10, fontweight="bold",
    )
    for yi, zone in enumerate(zones):
        subset = spatial[spatial["المنطقة"] == zone]
        left = 0.0
        for _, row in subset.iterrows():
            value = float(row["النسبة_داخل_المنطقة"])
            ax_zones.barh(
                yi, value, left=left, height=0.60,
                color=row["اللون"], edgecolor="#FBFAF7", linewidth=0.45,
            )
            if value >= 13:
                ax_zones.text(
                    left + value / 2, yi, f"{value:.0f}%",
                    ha="center", va="center", fontsize=7.5,
                    color="white" if rgb_luminance(tuple(
                        int(row["اللون"][j:j+2], 16) for j in (1, 3, 5)
                    )) < 0.40 else "#172A34",
                    fontweight="bold",
                )
            left += value
        ax_zones.text(
            -2, yi, ar(zone), ha="right", va="center",
            fontsize=8.5, color="#44595F",
        )
    ax_zones.invert_yaxis()
    for side in ("top", "right", "left"):
        ax_zones.spines[side].set_visible(False)
    ax_zones.spines["bottom"].set_color("#D8D1C6")
    ax_zones.tick_params(axis="x", length=0)

    ax_compare = fig.add_subplot(gs[1, 0])
    ax_compare.set_facecolor("#FBFAF7")
    ax_compare.axis("off")
    ax_compare.set_title(
        ar("القطعة مقابل الخلفية"),
        fontsize=12, color="#203641", pad=10, fontweight="bold",
    )
    background = ~foreground
    if foreground.any() and background.sum() > 10:
        fg_rgb = np.median(rgb[foreground], axis=0).astype(int)
        bg_rgb = np.median(rgb[background], axis=0).astype(int)
        delta = float(deltaE_ciede2000(
            np.median(lab[foreground], axis=0),
            np.median(lab[background], axis=0),
        ))
        for x, color, label, sample in [
            (0.06, rgb_to_hex(fg_rgb), "متوسط لون القطعة", fg_rgb),
            (0.55, rgb_to_hex(bg_rgb), "متوسط لون الخلفية", bg_rgb),
        ]:
            ax_compare.add_patch(Rectangle(
                (x, 0.32), 0.36, 0.38,
                transform=ax_compare.transAxes, facecolor=color,
                edgecolor="#E0D9CE",
            ))
            ax_compare.text(
                x, 0.23, ar(label),
                transform=ax_compare.transAxes, fontsize=8.5, color="#637276",
            )
            ax_compare.text(
                x, 0.12, rgb_to_hex(sample),
                transform=ax_compare.transAxes, fontsize=8.5,
                color="#203641", fontweight="bold",
            )
        ax_compare.text(
            0.50, 0.88, ar(f"ΔE00 = {delta:.2f}"),
            transform=ax_compare.transAxes, ha="center",
            fontsize=13, color="#A47C4E", fontweight="bold",
        )
    else:
        ax_compare.text(
            0.5, 0.5,
            ar("لا توجد خلفية كافية لإجراء المقارنة"),
            transform=ax_compare.transAxes, ha="center", va="center",
            fontsize=10, color="#68777A",
        )

    ax_chroma = fig.add_subplot(gs[1, 1])
    ax_chroma.set_facecolor("#FBFAF7")
    chroma = np.hypot(lab[..., 1], lab[..., 2])
    chroma_values = chroma[foreground]
    selected_map = np.where(foreground, chroma, np.nan)
    im = ax_chroma.imshow(selected_map, cmap="viridis")
    ax_chroma.axis("off")
    ax_chroma.set_title(
        ar("خريطة شدة التشبع اللوني داخل القطعة"),
        fontsize=12, color="#203641", pad=10, fontweight="bold",
    )
    fig.colorbar(im, ax=ax_chroma, fraction=0.035, pad=0.02, label=ar("Chroma"))
    if len(chroma_values):
        limits = [
            (chroma_values < LOW_CHROMA_LIMIT, "منخفض"),
            ((chroma_values >= LOW_CHROMA_LIMIT) & (chroma_values < 35), "متوسط"),
            (chroma_values >= 35, "مرتفع"),
        ]
        text = "     ".join(
            f"{label}: {np.mean(mask) * 100:.1f}%"
            for mask, label in limits
        )
        ax_chroma.text(
            0.02, -0.08, ar(text), transform=ax_chroma.transAxes,
            fontsize=8.5, color="#53656A",
        )

    save_figure(fig, out, dpi=200)


def plot_color_relationship_board(palette, contrast, title, out):
    """لوحة خصائص الألوان وعلاقاتها الإدراكية في صورة واحدة."""
    count = len(palette)
    fig = plt.figure(figsize=(20, 14), facecolor="#F4F1EB")
    gs = fig.add_gridspec(
        1, 2,
        left=0.04, right=0.97, bottom=0.08, top=0.86,
        width_ratios=[1.25, 1.0],
        wspace=0.28,
    )
    _board_header(
        fig, "HERITAGE COLOR ATLAS  /  BOARD 03",
        f"لوحة خصائص الألوان والتباين — {title}",
        "الخصائص الرقمية ممثلة بمقاييس لونية، ومصفوفة الفروق تقيس المسافة الإدراكية بين كل زوج",
    )

    ax_props = fig.add_subplot(gs[0, 0])
    ax_props.set_facecolor("#FBFAF7")
    ax_props.set_xlim(0, 7.1)
    ax_props.set_ylim(-0.7, count + 1.3)
    ax_props.invert_yaxis()
    ax_props.axis("off")
    metrics = [
        ("H°", "درجة_الصبغة", 360),
        ("S", "التشبع", 100),
        ("V", "السطوع", 100),
        ("L*", "الإضاءة_المدركة", 100),
        ("C*", "قوة_اللون_الإدراكية", 130),
    ]
    ax_props.text(
        0.02, -0.55, ar("اللون"),
        fontsize=9, color="#52666B", fontweight="bold",
    )
    ax_props.text(
        0.90, -0.55, ar("HEX  /  النسبة"),
        fontsize=9, color="#52666B", fontweight="bold",
    )
    for j, (label, _, _) in enumerate(metrics):
        ax_props.text(
            2.35 + j * 0.90, -0.55, label,
            fontsize=9, color="#52666B", fontweight="bold",
            ha="center",
        )

    for i, (_, row) in enumerate(palette.iterrows()):
        y = i + 0.15
        color = row["اللون"]
        ax_props.add_patch(Rectangle(
            (0.03, y), 0.30, 0.62,
            facecolor=color, edgecolor="#D5CEC3", linewidth=0.6,
        ))
        ax_props.text(
            0.43, y + 0.31, ar(f"{i+1:02d}"),
            fontsize=8, color="#637276", va="center",
        )
        ax_props.text(
            0.90, y + 0.39, color,
            fontsize=8, color="#203641", va="center", fontweight="bold",
        )
        ax_props.text(
            0.90, y + 0.14, f'{row["النسبة_المئوية"]:.1f}%',
            fontsize=7.5, color="#7A8586", va="center",
        )
        for j, (label, key, maximum) in enumerate(metrics):
            x = 1.95 + j * 0.90
            value = float(row[key])
            fraction = float(np.clip(value / maximum, 0, 1))
            ax_props.add_patch(Rectangle(
                (x, y + 0.22), 0.68, 0.22,
                facecolor="#E7E2D9", edgecolor="none",
            ))
            ax_props.add_patch(Rectangle(
                (x, y + 0.22), 0.68 * fraction, 0.22,
                facecolor=color, edgecolor="none",
            ))
            ax_props.text(
                x + 0.34, y + 0.54,
                f"{value:.0f}" if value >= 10 else f"{value:.1f}",
                ha="center", va="center", fontsize=6.8, color="#52666B",
            )

    ax_props.set_title(
        ar("بصمة كل لون — الخصائص النسبية داخل الباليت"),
        loc="left", fontsize=12, color="#203641", pad=12, fontweight="bold",
    )

    ax_delta = fig.add_subplot(gs[0, 1])
    ax_delta.set_facecolor("#FBFAF7")
    matrix = np.zeros((count, count), dtype=float)
    for _, row in contrast.iterrows():
        i = int(row["فهرس_اللون_الأول"]) - 1
        j = int(row["فهرس_اللون_الثاني"]) - 1
        matrix[i, j] = matrix[j, i] = float(row["فرق_الألوان"])
    im = ax_delta.imshow(matrix, cmap="magma", interpolation="nearest")
    tick_step = 1 if count <= 14 else 2
    ticks = list(range(0, count, tick_step))
    ax_delta.set_xticks(ticks)
    ax_delta.set_yticks(ticks)
    ax_delta.set_xticklabels([str(i + 1) for i in ticks], fontsize=7)
    ax_delta.set_yticklabels([str(i + 1) for i in ticks], fontsize=7)
    ax_delta.set_xlabel(ar("رقم اللون في الباليت"), fontsize=9, color="#52666B")
    ax_delta.set_ylabel(ar("رقم اللون في الباليت"), fontsize=9, color="#52666B")
    ax_delta.set_title(
        ar("مصفوفة اختلاف الألوان ΔE00"),
        fontsize=12, color="#203641", pad=12, fontweight="bold",
    )
    if count <= 12:
        for i in range(count):
            for j in range(count):
                ax_delta.text(
                    j, i, f"{matrix[i, j]:.0f}",
                    ha="center", va="center", fontsize=6.2,
                    color="white" if matrix[i, j] > np.nanmax(matrix) * 0.52 else "#26212B",
                )
    fig.colorbar(im, ax=ax_delta, fraction=0.046, pad=0.04, label=ar("فرق اللون الإدراكي ΔE00"))

    fig.text(
        0.045, 0.045,
        ar("القيم تصف الألوان الظاهرة في الصورة؛ ولا تمثل تحديدًا كيميائيًا للأصباغ أو حكمًا على أصالة القطعة."),
        fontsize=8.5, color="#788487",
    )
    save_figure(fig, out, dpi=200)

