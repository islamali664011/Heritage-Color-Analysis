# -*- coding: utf-8 -*-
"""
محرك تحليل ألوان التراث الثقافي — إصدار Kaggle

الوظائف:
- إدخال صورة واحدة إلزامية وحتى ثلاث صور.
- تحسين نسخة من كل صورة مرة واحدة فقط.
- الاحتفاظ بالصورة الأصلية لاستخراج الألوان.
- تحديد القطعة بمضلع تفاعلي عبر ipympl.
- استخراج ما يصل إلى 20 مجموعة لونية باستخدام MiniBatchKMeans في LAB.
- تحليل التوزيع المكاني والتباين والسيطرة والتنوع اللوني.
- إنشاء الرسوم والجداول والتقارير لكل صورة.
- مقارنة الباليت بين الصور عند إدخال صورتين أو ثلاث.

ملاحظة: المقارنة اللونية وصفية ولا تثبت أصالة القطعة أو نوع الصبغة الكيميائي.
"""

# ============================================================
# 1. فحص المتطلبات وتثبيت المكتبات الناقصة
# ============================================================

import sys
import subprocess
import importlib.util

_REQUIRED = {
    "arabic_reshaper": "arabic-reshaper",
    "bidi": "python-bidi",
    "cv2": "opencv-python-headless",
    "sklearn": "scikit-learn",
    "skimage": "scikit-image",
    "PIL": "Pillow",
    "scipy": "scipy",
    "matplotlib": "matplotlib",
    "pandas": "pandas",
    "ipympl": "ipympl",
}

_missing = [
    package
    for module, package in _REQUIRED.items()
    if importlib.util.find_spec(module) is None
]

if _missing:
    print("جارٍ تثبيت المكتبات الناقصة:", "، ".join(_missing))
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "-q", *_missing
    ])


# ============================================================
# 2. الاستيراد وتفعيل واجهة Kaggle التفاعلية
# ============================================================

from pathlib import Path
from io import BytesIO
from itertools import combinations

import json
import warnings
import hashlib

import numpy as np
import pandas as pd
import cv2

from PIL import Image, ImageOps, ImageCms
from IPython import get_ipython
from IPython.display import display

from arabic_reshaper import reshape
from bidi.algorithm import get_display

from sklearn.cluster import MiniBatchKMeans
from scipy.optimize import linear_sum_assignment

from skimage.color import rgb2lab, lab2rgb, deltaE_ciede2000

_ip = get_ipython()
if _ip is None:
    raise RuntimeError("يجب تشغيل المشروع داخل Kaggle Notebook أو Jupyter Notebook.")

try:
    # ipympl هو backend العرض التفاعلي المستخدم في Kaggle.
    _ip.run_line_magic("matplotlib", "widget")
except Exception as exc:
    raise RuntimeError(
        "تعذر تفعيل ipympl. تأكد من تثبيت المكتبة وتفعيل عناصر Jupyter التفاعلية."
    ) from exc

import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.backend_bases import MouseButton
from matplotlib.patches import Rectangle


# ============================================================
# 3. إعدادات المشروع — عدّل مسارات الصور فقط
# ============================================================

# الصورة الأولى إلزامية.
IMAGE_PATH_1 = "/kaggle/input/datasets/islamali23/islam2/اسم_الصورة.jpeg"

# الصورتان الثانية والثالثة اختياريتان.
IMAGE_PATH_2 = None
IMAGE_PATH_3 = None

OUTPUT_DIR = "/kaggle/working/تحليل_ألوان_التراث"

NUMBER_OF_COLORS = 20
MAX_IMAGE_SIDE = 1400
SAMPLE_PIXELS = 70000
RANDOM_STATE = 42

GRID_ROWS = 4
GRID_COLUMNS = 4

LOW_CHROMA_LIMIT = 12.0

# هذا الإعداد وصفي فقط؛ مقارنة الباليت لا تعني إثبات أن الصور للقطعة نفسها.
COMPARE_AS_SAME_OBJECT = False

IMAGE_PATHS = [
    path for path in (IMAGE_PATH_1, IMAGE_PATH_2, IMAGE_PATH_3)
    if path is not None and str(path).strip()
]

if not IMAGE_PATHS:
    raise ValueError("يجب إدخال مسار صورة واحدة على الأقل في IMAGE_PATH_1.")

if len(IMAGE_PATHS) > 3:
    raise ValueError("الحد الأقصى لعدد الصور هو ثلاث صور.")


# ============================================================
# 4. معالجة اللغة العربية وتهيئة الخطوط
# ============================================================

def ar(text):
    """تشكيل الحروف العربية وضبط اتجاه العرض من اليمين إلى اليسار."""
    return get_display(reshape(str(text)))


def configure_arabic_font():
    candidates = []

    patterns = (
        "/usr/share/fonts/**/*NotoSansArabic*.ttf",
        "/usr/share/fonts/**/*NotoNaskhArabic*.ttf",
        "/usr/share/fonts/**/*Amiri*.ttf",
        "/usr/share/fonts/**/*DejaVuSans.ttf",
    )

    for pattern in patterns:
        candidates.extend(Path("/").glob(pattern.lstrip("/")))

    if candidates:
        chosen = str(candidates[0])
        try:
            fm.fontManager.addfont(chosen)
            plt.rcParams["font.family"] = [
                fm.FontProperties(fname=chosen).get_name(),
                "DejaVu Sans",
            ]
        except Exception:
            plt.rcParams["font.family"] = "DejaVu Sans"
    else:
        plt.rcParams["font.family"] = "DejaVu Sans"

    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["axes.facecolor"] = "white"


configure_arabic_font()


# ============================================================
# 5. أدوات العرض والحساب
# ============================================================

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


# ============================================================
# 6. تحسين نسخة الصورة مرة واحدة فقط
# ============================================================

def enhance_image_one_level(img):
    img = np.asarray(img)

    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)

    # معالجة الصور الرمادية.
    if img.ndim == 2:
        clahe = cv2.createCLAHE(
            clipLimit=1.15,
            tileGridSize=(8, 8),
        )
        contrast = clahe.apply(img)
        base = cv2.addWeighted(img, 0.65, contrast, 0.35, 0)
        blurred = cv2.GaussianBlur(base, (0, 0), sigmaX=0.8)
        result = cv2.addWeighted(base, 1.18, blurred, -0.18, 0)

    # معالجة الصور الملونة بصيغة RGB.
    elif img.ndim == 3 and img.shape[2] in (3, 4):
        if img.shape[2] == 4:
            color = img[:, :, :3]
            alpha = img[:, :, 3]
        else:
            color = img
            alpha = None

        lab_img = cv2.cvtColor(color, cv2.COLOR_RGB2LAB)
        L, A, B = cv2.split(lab_img)

        clahe = cv2.createCLAHE(
            clipLimit=1.15,
            tileGridSize=(8, 8),
        )
        L_enhanced = clahe.apply(L)
        L_final = cv2.addWeighted(L, 0.65, L_enhanced, 0.35, 0)
        contrast = cv2.cvtColor(
            cv2.merge((L_final, A, B)),
            cv2.COLOR_LAB2RGB,
        )

        blurred = cv2.GaussianBlur(contrast, (0, 0), sigmaX=0.8)
        sharpened = cv2.addWeighted(contrast, 1.18, blurred, -0.18, 0)

        result = (
            np.dstack((sharpened, alpha))
            if alpha is not None
            else sharpened
        )
    else:
        raise ValueError("صيغة الصورة غير مدعومة للتحسين.")

    return np.clip(result, 0, 255).astype(np.uint8)


# ============================================================
# 7. التحديد التفاعلي للقطعة باستخدام مضلع
# ============================================================

def select_polygon_mask(rgb):
    h, w = rgb.shape[:2]

    fig, ax = plt.subplots(figsize=(12, 8))
    ax.imshow(rgb)
    ax.set_title(
        ar(
            "حدد حدود القطعة بالنقر بالزر الأيسر؛ "
            "الزر الأيمن يحذف آخر نقطة؛ اضغط Enter للانتهاء"
        )
    )
    ax.axis("off")
    display(fig)

    try:
        points = plt.ginput(
            n=-1,
            timeout=0,
            show_clicks=True,
            mouse_add=MouseButton.LEFT,
            mouse_pop=MouseButton.RIGHT,
            mouse_stop=MouseButton.MIDDLE,
        )
    finally:
        plt.close(fig)

    if len(points) < 3:
        raise ValueError("يجب تحديد ثلاث نقاط على الأقل حول القطعة.")

    polygon = np.rint(np.asarray(points)).astype(np.int32)
    polygon[:, 0] = np.clip(polygon[:, 0], 0, w - 1)
    polygon[:, 1] = np.clip(polygon[:, 1], 0, h - 1)

    if cv2.contourArea(polygon) < 10:
        raise ValueError("المضلع المحدد صغير جدًا أو غير صالح.")

    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [polygon.reshape((-1, 1, 2))], 1)
    foreground = mask.astype(bool)

    if foreground.sum() < 100:
        raise ValueError("منطقة القطعة المحددة صغيرة جدًا.")

    return foreground


# ============================================================
# 8. قراءة الصورة وتجهيزها للتحليل
# ============================================================

def read_image(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"لم يتم العثور على الصورة: {path}")

    with Image.open(path) as im0:
        original_size = im0.size
        im = ImageOps.exif_transpose(im0)
        icc = im.info.get("icc_profile")
        alpha = im.getchannel("A") if "A" in im.getbands() else None
        rgb_pil = im.convert("RGB")

        if icc:
            try:
                src = ImageCms.ImageCmsProfile(BytesIO(icc))
                dst = ImageCms.createProfile("sRGB")
                rgb_pil = ImageCms.profileToProfile(
                    rgb_pil,
                    src,
                    dst,
                    outputMode="RGB",
                )
            except Exception:
                warnings.warn(
                    ar("تعذر تحويل ملف الألوان المضمن؛ استُخدم تحويل لوني اعتيادي.")
                )

        if alpha is not None:
            rgba_srgb = rgb_pil.convert("RGBA")
            rgba_srgb.putalpha(alpha)
            bg = Image.new("RGBA", rgba_srgb.size, (255, 255, 255, 255))
            rgb_pil = Image.alpha_composite(bg, rgba_srgb).convert("RGB")

        if max(rgb_pil.size) > MAX_IMAGE_SIDE:
            rgb_pil.thumbnail(
                (MAX_IMAGE_SIDE, MAX_IMAGE_SIDE),
                Image.Resampling.LANCZOS,
            )

        original_rgb = np.asarray(rgb_pil, dtype=np.uint8).copy()

    h, w = original_rgb.shape[:2]

    # نسخة محسّنة واحدة لأغراض المعاينة وتحديد حدود القطعة.
    enhanced_rgb = enhance_image_one_level(original_rgb)

    # استخراج الألوان لاحقًا سيكون من original_rgb وليس enhanced_rgb.
    foreground = select_polygon_mask(enhanced_rgb)

    digest = hashlib.sha256()
    with path.open("rb") as image_file:
        for chunk in iter(lambda: image_file.read(1024 * 1024), b""):
            digest.update(chunk)

    meta = {
        "اسم_الملف": path.name,
        "أبعاد_الصورة_الأصلية": [int(original_size[0]), int(original_size[1])],
        "أبعاد_الصورة_المحللة": [int(w), int(h)],
        "طريقة_تحديد_القطعة": "مضلع تفاعلي يحدده المستخدم",
        "طريقة_تحسين_الصورة": "CLAHE + Sharpening مرة واحدة؛ نسخة للمعاينة فقط",
        "مصدر_استخراج_الألوان": "الصورة الأصلية بعد تصحيح الاتجاه وملف اللون وتغيير الحجم",
        "نسبة_مساحة_القطعة": round(float(foreground.mean() * 100), 3),
        "بصمة_التحقق": digest.hexdigest(),
    }

    return original_rgb, enhanced_rgb, foreground, meta


# ============================================================
# 9. استخراج الباليت اللونية باستخدام MiniBatchKMeans
# ============================================================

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


# ============================================================
# 10. التحليل المكاني للألوان
# ============================================================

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


# ============================================================
# 11. التباين والعلاقات اللونية
# ============================================================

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


# ============================================================
# 12. قياس السيطرة والتنوع اللوني
# ============================================================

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


# ============================================================
# 13. لوحة الألوان الرئيسية
# ============================================================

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


# ============================================================
# 14. باليت خصائص كل لون
# ============================================================

def plot_color_properties(palette, title, out):
    metrics = [
        ("درجة الصبغة", "درجة_الصبغة", 360),
        ("التشبع", "التشبع", 100),
        ("السطوع", "السطوع", 100),
        ("الإضاءة المدركة", "الإضاءة_المدركة", 100),
        ("قوة اللون", "قوة_اللون_الإدراكية", 130),
    ]

    fig, axes = plt.subplots(
        len(palette),
        1,
        figsize=(13, max(4, len(palette) * 0.76)),
        squeeze=False,
    )

    for i, (_, row) in enumerate(palette.iterrows()):
        ax = axes[i, 0]
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

        ax.add_patch(Rectangle(
            (0, 0.13), 0.11, 0.74,
            color=row["اللون"],
            transform=ax.transAxes,
        ))
        ax.text(
            0.125, 0.5, ar(f"اللون {i + 1}"),
            transform=ax.transAxes,
            va="center",
            fontsize=9,
        )

        for j, (label, key, scale) in enumerate(metrics):
            left = 0.25 + j * 0.148
            val = float(row[key])
            fraction = np.clip(val / scale, 0, 1)

            ax.add_patch(Rectangle(
                (left, 0.34), 0.125, 0.28,
                color="#E9E9E9",
                transform=ax.transAxes,
            ))
            ax.add_patch(Rectangle(
                (left, 0.34), 0.125 * fraction, 0.28,
                color=row["اللون"],
                transform=ax.transAxes,
            ))
            ax.text(
                left + 0.0625, 0.79, ar(label),
                transform=ax.transAxes,
                ha="center",
                fontsize=8,
            )
            ax.text(
                left + 0.0625, 0.12, f"{val:.1f}",
                transform=ax.transAxes,
                ha="center",
                fontsize=8,
            )

    fig.suptitle(ar(title), fontsize=15)
    save_figure(fig, out)


# ============================================================
# 15. باليت التوزيع اللوني حسب مناطق القطعة
# ============================================================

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


# ============================================================
# 16. الخريطة الشبكية للتوزيع المكاني
# ============================================================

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


# ============================================================
# 17. خريطة التباين والسيطرة
# ============================================================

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


# ============================================================
# 18. باليت القطعة والخلفية
# ============================================================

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


# ============================================================
# 19. خريطة التشبع ومؤشرات البهتان
# ============================================================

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