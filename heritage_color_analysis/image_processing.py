# -*- coding: utf-8 -*-
"""قراءة الصور، تحسين نسخة للمعاينة، وإنشاء قناع مضلع تفاعلي."""

import hashlib
import warnings
from pathlib import Path
from io import BytesIO

import numpy as np
import cv2
import matplotlib.pyplot as plt
from matplotlib.backend_bases import MouseButton
from IPython.display import display
from PIL import Image, ImageOps, ImageCms

from .arabic_utils import ar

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

def load_image_rgb(path):
    """قراءة الصورة وتصحيح الاتجاه وملف اللون وتجهيز RGB دون تحديد القناع."""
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
                    rgb_pil, src, dst, outputMode="RGB"
                )
            except Exception:
                warnings.warn(
                    ar("تعذر تحويل ملف الألوان المضمن؛ استُخدم تحويل لوني اعتيادي.")
                )

        if alpha is not None:
            rgba_srgb = rgb_pil.convert("RGBA")
            rgba_srgb.putalpha(alpha)
            background = Image.new(
                "RGBA", rgba_srgb.size, (255, 255, 255, 255)
            )
            rgb_pil = Image.alpha_composite(
                background, rgba_srgb
            ).convert("RGB")

        if max(rgb_pil.size) > MAX_IMAGE_SIDE:
            rgb_pil.thumbnail(
                (MAX_IMAGE_SIDE, MAX_IMAGE_SIDE),
                Image.Resampling.LANCZOS,
            )

        original_rgb = np.asarray(rgb_pil, dtype=np.uint8).copy()

    digest = hashlib.sha256()
    with path.open("rb") as image_file:
        for chunk in iter(lambda: image_file.read(1024 * 1024), b""):
            digest.update(chunk)

    h, w = original_rgb.shape[:2]
    meta = {
        "اسم_الملف": path.name,
        "أبعاد_الصورة_الأصلية": [int(original_size[0]), int(original_size[1])],
        "أبعاد_الصورة_المحللة": [int(w), int(h)],
        "بصمة_التحقق": digest.hexdigest(),
    }
    return original_rgb, meta


def create_polygon_mask(shape, polygon_points):
    """تحويل نقاط المضلع القادمة من واجهة الويب إلى قناع ثنائي."""
    h, w = shape[:2]
    points = np.asarray(polygon_points, dtype=np.float32)

    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
        raise ValueError("يجب تحديد ثلاث نقاط على الأقل حول القطعة.")

    polygon = np.rint(points).astype(np.int32)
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


def read_image(path, polygon_points=None):
    """قراءة صورة وتحديد المنطقة إما من مضلع الويب أو من Kaggle تفاعليًا."""
    original_rgb, meta = load_image_rgb(path)
    h, w = original_rgb.shape[:2]

    # تحسين نسخة المعاينة مرة واحدة؛ التحليل اللوني يستخدم الأصلية.
    enhanced_rgb = enhance_image_one_level(original_rgb)

    if polygon_points is None:
        foreground = select_polygon_mask(enhanced_rgb)
        selection_method = "مضلع تفاعلي عبر Matplotlib"
    else:
        foreground = create_polygon_mask((h, w), polygon_points)
        selection_method = "مضلع تفاعلي عبر واجهة الويب"

    meta.update({
        "طريقة_تحديد_القطعة": selection_method,
        "طريقة_تحسين_الصورة": "CLAHE + Sharpening مرة واحدة؛ نسخة للمعاينة فقط",
        "مصدر_استخراج_الألوان": "الصورة الأصلية بعد تصحيح الاتجاه وملف اللون وتغيير الحجم",
        "نسبة_مساحة_القطعة": round(float(foreground.mean() * 100), 3),
    })

    return original_rgb, enhanced_rgb, foreground, meta
