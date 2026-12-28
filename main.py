# -*- coding: utf-8 -*-
"""نقطة تشغيل محرك تحليل ألوان التراث الثقافي في Kaggle."""

from IPython import get_ipython

ip = get_ipython()
if ip is None:
    raise RuntimeError(
        "شغّل هذا الملف داخل Kaggle Notebook أو Jupyter Notebook."
    )

# يجب تفعيل ipympl قبل استيراد الوحدات التي تستورد matplotlib.pyplot.
ip.run_line_magic("matplotlib", "widget")

from heritage_color_analysis.arabic_utils import configure_arabic_font
from heritage_color_analysis.main_runner import main

configure_arabic_font()

RESULTS, COMPARISONS = main()
