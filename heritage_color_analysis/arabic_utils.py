# -*- coding: utf-8 -*-
"""أدوات عرض النصوص العربية وتهيئة الخطوط."""

from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from arabic_reshaper import reshape
from bidi.algorithm import get_display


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

