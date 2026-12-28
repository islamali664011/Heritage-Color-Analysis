# -*- coding: utf-8 -*-
"""إعدادات تشغيل محرك تحليل ألوان التراث الثقافي."""

# الصورة الأولى إلزامية. عدّل المسار إلى ملف الصورة في Kaggle.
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

# إعداد وصفي؛ لا يُفعّل استنتاج أن الصور لقطعة واحدة تلقائيًا.
COMPARE_AS_SAME_OBJECT = False


def get_image_paths():
    """إرجاع مسارات الصور المدخلة والتحقق من العدد."""
    paths = [
        path for path in (IMAGE_PATH_1, IMAGE_PATH_2, IMAGE_PATH_3)
        if path is not None and str(path).strip()
    ]

    if not paths:
        raise ValueError("يجب إدخال مسار صورة واحدة على الأقل في IMAGE_PATH_1.")

    if len(paths) > 3:
        raise ValueError("الحد الأقصى لعدد الصور هو ثلاث صور.")

    return paths
