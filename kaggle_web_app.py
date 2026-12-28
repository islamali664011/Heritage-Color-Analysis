# -*- coding: utf-8 -*-
"""Heritage Color Studio — Gradio 6 web application."""

from __future__ import annotations


# ============================================================
# إعدادات المستخدم — أدخل بياناتك هنا مباشرة
# لا ترفع رمز ngrok الحقيقي إلى GitHub
# ============================================================

NGROK_AUTHTOKEN = "PASTE_YOUR_NGROK_AUTHTOKEN_HERE"
WEB_USERNAME = "CHANGE_THIS_USERNAME"
WEB_PASSWORD = "CHANGE_THIS_PASSWORD"

SERVER_HOST = "0.0.0.0"
SERVER_PORT = 7860
MAX_CONCURRENT_ANALYSES = 2

# ============================================================
# تجهيز المشروع وتثبيت المكتبات الناقصة تلقائيًا
# ============================================================

import os
import sys
import time
import subprocess
import importlib.util
from pathlib import Path

REPOSITORY_URL = "https://github.com/islamali664011/Heritage-Color-Analysis.git"
PROJECT_DIR = Path("/kaggle/working/Heritage-Color-Analysis")

if not (PROJECT_DIR / "heritage_color_analysis" / "pipeline.py").is_file():
    PROJECT_DIR.parent.mkdir(parents=True, exist_ok=True)
    if PROJECT_DIR.exists():
        raise RuntimeError(
            f"المجلد موجود لكنه لا يحتوي على محرك التحليل: {PROJECT_DIR}. "
            "احذف المجلد الناقص ثم أعد التشغيل."
        )
    subprocess.check_call(["git", "clone", REPOSITORY_URL, str(PROJECT_DIR)])

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))
os.chdir(PROJECT_DIR)

_REQUIRED = {
    "cv2": "opencv-python-headless",
    "gradio": "gradio>=6,<7",
    "pyngrok": "pyngrok>=7.2",
    "sklearn": "scikit-learn",
    "skimage": "scikit-image",
    "PIL": "Pillow",
    "arabic_reshaper": "arabic-reshaper",
    "bidi": "python-bidi",
    "pandas": "pandas",
    "numpy": "numpy",
    "scipy": "scipy",
    "matplotlib": "matplotlib",
    "IPython": "ipython",
}

_missing = [
    package for module, package in _REQUIRED.items()
    if importlib.util.find_spec(module) is None
]

if _missing:
    print("جارٍ تثبيت المكتبات الناقصة:", ", ".join(_missing))
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "-q", *_missing
    ])

if not NGROK_AUTHTOKEN or NGROK_AUTHTOKEN == "PASTE_YOUR_NGROK_AUTHTOKEN_HERE":
    raise ValueError("ضع NGROK_AUTHTOKEN الحقيقي أعلى الملف.")
if not WEB_USERNAME or WEB_USERNAME == "CHANGE_THIS_USERNAME":
    raise ValueError("حدد اسم المستخدم الذي تختاره في WEB_USERNAME.")
if not WEB_PASSWORD or WEB_PASSWORD == "CHANGE_THIS_PASSWORD":
    raise ValueError("حدد كلمة مرور خاصة بك في WEB_PASSWORD.")
if len(WEB_PASSWORD) < 10:
    raise ValueError("استخدم كلمة مرور لا تقل عن 10 أحرف.")

from pyngrok import conf, ngrok


import tempfile
import zipfile
from pathlib import Path
from itertools import combinations

import cv2
import gradio as gr
import numpy as np
import pandas as pd

from heritage_color_analysis.image_processing import (
    load_image_rgb, enhance_image_one_level, create_polygon_mask
)
from heritage_color_analysis.pipeline import analyze_prepared_image, compare_palettes
from heritage_color_analysis.arabic_utils import configure_arabic_font

configure_arabic_font()


CSS = r"""
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=IBM+Plex+Sans+Arabic:wght@400;500;600;700&display=swap');
:root { --heritage-ink:#172a35; --heritage-gold:#c5a477; }
body,.gradio-container {font-family:'DM Sans','IBM Plex Sans Arabic',sans-serif!important}
.gradio-container {max-width:1500px!important;margin:auto!important;background:#f7f5f1!important}
#hero {background:linear-gradient(120deg,#172a35,#263d47 60%,#43524f);color:#f8f3e9;border-radius:24px;padding:36px 40px;margin:12px 0 22px;position:relative;overflow:hidden}
#hero:after {content:'';position:absolute;width:310px;height:310px;border:1px solid #d7be9638;border-radius:50%;right:-85px;top:-135px;box-shadow:0 0 0 30px #d7be960a,0 0 0 65px #d7be9608}
#hero .eyebrow {color:#d9bd91;letter-spacing:.18em;font-size:11px;font-weight:700}
#hero h1 {font-size:clamp(30px,4vw,48px);line-height:1.1;margin:12px 0;font-weight:700}
#hero p {color:#d4dadd;max-width:720px;font-size:15px;line-height:1.8}
#hero .swatches {display:flex;gap:7px;margin-top:22px}
#hero .swatches span {width:46px;height:7px;border-radius:20px;display:block}
.section-title {color:#203641;font-weight:700;font-size:20px}
.subtle {color:#718087;font-size:13px}
.gradio-container button.primary {background:#243d47!important;border-color:#243d47!important}
.gradio-container button.primary:hover {background:#34515b!important}
.gradio-container .block,.gradio-container .panel {border-radius:15px!important}
#run-analysis {min-height:54px;font-weight:700;font-size:16px}
#results-panel {border:1px solid #e6dfd4;border-radius:18px;padding:16px;background:white}
footer {display:none!important}
"""

HERO = """
<div id="hero" dir="ltr">
  <div class="eyebrow">CULTURAL HERITAGE · DIGITAL COLOR RESEARCH</div>
  <h1>Heritage Color Studio</h1>
  <p>Explore the visual language of heritage objects through color extraction, spatial distribution and perceptual color analysis.</p>
  <div class="swatches">
    <span style="background:#c5a477"></span><span style="background:#9a745d"></span>
    <span style="background:#75847a"></span><span style="background:#a8a18b"></span>
    <span style="background:#65717d"></span><span style="background:#d8c8aa"></span>
  </div>
</div>
"""


def prepare_uploaded_image(filepath):
    if not filepath:
        return None, None, [], False, "ارفع صورة لبدء تحديد القطعة."
    original, metadata = load_image_rgb(filepath)
    enhanced = enhance_image_one_level(original)
    state = {
        "original_rgb": original,
        "enhanced_rgb": enhanced,
        "metadata": metadata,
        "filename": Path(filepath).name,
    }
    return enhanced, state, [], False, "تم تجهيز الصورة. انقر على حدود القطعة لإضافة نقاط المضلع."


def draw_polygon_overlay(image, points, closed=False):
    if image is None:
        return None
    canvas = np.asarray(image).copy()
    if canvas.dtype != np.uint8:
        canvas = np.clip(canvas, 0, 255).astype(np.uint8)
    if points:
        pts = np.asarray(points, dtype=np.int32).reshape(-1, 1, 2)
        if len(points) >= 2:
            cv2.polylines(
                canvas, [pts], isClosed=bool(closed),
                color=(224, 177, 105), thickness=max(2, round(min(canvas.shape[:2])/500)),
                lineType=cv2.LINE_AA,
            )
        radius = max(4, round(min(canvas.shape[:2])/120))
        for x, y in points:
            cv2.circle(canvas, (int(x), int(y)), radius, (25, 48, 58), -1, cv2.LINE_AA)
            cv2.circle(canvas, (int(x), int(y)), radius, (235, 194, 128), 2, cv2.LINE_AA)
        if closed and len(points) >= 3:
            x, y = points[0]
            cv2.circle(canvas, (int(x), int(y)), radius+2, (255,255,255), 2, cv2.LINE_AA)
    return canvas


def add_polygon_point(prepared, points, _closed, evt: gr.SelectData):
    if prepared is None:
        raise gr.Error("ارفع الصورة أولًا.")
    if _closed:
        raise gr.Error("المضلع مغلق بالفعل. اضغط إعادة التحديد إذا أردت تغييره.")
    preview = prepared["enhanced_rgb"]
    index = evt.index
    if not isinstance(index, (tuple, list)) or len(index) != 2 or any(v is None for v in index):
        raise gr.Error("تعذر قراءة موضع النقرة. جرّب النقر داخل الصورة.")
    x, y = int(round(float(index[0]))), int(round(float(index[1])))
    h, w = preview.shape[:2]
    x, y = int(np.clip(x,0,w-1)), int(np.clip(y,0,h-1))
    updated = list(points or [])
    updated.append([x,y])
    return draw_polygon_overlay(preview,updated), updated, False, f"تمت إضافة النقطة {len(updated)} · ({x}, {y})"


def finish_polygon(prepared, points):
    points = list(points or [])
    if prepared is None:
        raise gr.Error("ارفع الصورة أولًا.")
    if len(points) < 3:
        raise gr.Error("يجب تحديد ثلاث نقاط على الأقل لإغلاق المضلع.")
    base = prepared["enhanced_rgb"]
    return draw_polygon_overlay(base,points,True), True, f"تم إغلاق المضلع بنجاح · {len(points)} نقطة."


def undo_polygon_point(prepared, points):
    updated = list(points or [])[:-1]
    if prepared is None:
        raise gr.Error("ارفع الصورة أولًا.")
    base = prepared["enhanced_rgb"]
    if not updated:
        return base.copy(), [], False, "تم حذف جميع نقاط التحديد."
    return draw_polygon_overlay(base,updated), updated, False, f"تم حذف آخر نقطة · المتبقي {len(updated)} نقطة."


def reset_polygon(prepared):
    if prepared is None:
        return None, [], False, "ارفع صورة أولًا."
    return prepared["enhanced_rgb"], [], False, "تمت إعادة ضبط التحديد."


def run_web_analysis(*args):
    slots = []
    for i in range(3):
        filepath, prepared, points, closed = args[i*4:(i+1)*4]
        if filepath:
            if prepared is None:
                raise gr.Error(f"الصورة {i+1}: أعد رفع الصورة.")
            if not closed or len(points or []) < 3:
                raise gr.Error(f"الصورة {i+1}: أكمل تحديد المضلع وأغلقه.")
            slots.append((i+1, prepared, points))
    if not slots:
        raise gr.Error("يجب رفع صورة واحدة على الأقل.")

    output_dir = Path(tempfile.mkdtemp(prefix="heritage_color_studio_"))
    results, palette_frames, spatial_frames, gallery_items = {}, [], [], []

    for index, prepared, points in slots:
        tag = f"الصورة_{index}"
        original, enhanced = prepared["original_rgb"], prepared["enhanced_rgb"]
        mask = create_polygon_mask(original.shape[:2], points)
        metadata = dict(prepared["metadata"])
        metadata.update({
            "طريقة_تحديد_القطعة": "مضلع تفاعلي عبر واجهة الويب",
            "طريقة_تحسين_الصورة": "CLAHE + Sharpening مرة واحدة؛ نسخة للمعاينة فقط",
            "نسبة_مساحة_القطعة": round(float(mask.mean()*100),3),
            "عدد_نقاط_المضلع": len(points),
        })
        result = analyze_prepared_image(
            original_rgb=original, enhanced_rgb=enhanced,
            foreground=mask, meta=metadata, tag=tag, output_dir=output_dir,
        )
        results[tag] = result
        palette = result["palette"].copy()
        palette.insert(0,"الصورة",tag)
        palette_frames.append(palette)
        spatial = result["spatial"].copy()
        spatial.insert(0,"الصورة",tag)
        spatial_frames.append(spatial)
        gallery_items.extend(
            (str(file),file.stem.replace("_"," "))
            for file in sorted(output_dir.glob(f"{tag}_*.png"))
        )

    comparison_rows, comparisons = [], {}
    if len(results) >= 2:
        for tag_a,tag_b in combinations(results.keys(),2):
            matched,summary=compare_palettes(results[tag_a],results[tag_b],tag_a,tag_b,output_dir)
            comparisons[f"{tag_a}_مع_{tag_b}"]=summary
            comparison_rows.append(summary)

    palette_table=pd.concat(palette_frames,ignore_index=True)
    spatial_table=pd.concat(spatial_frames,ignore_index=True)
    comparison_table=pd.DataFrame(comparison_rows)
    report={
        "عدد_الصور":len(results),
        "الصور_المحللة":list(results.keys()),
        "عدد_الألوان_لكل_صورة":{k:int(len(v["palette"])) for k,v in results.items()},
        "عدد_مقارنات_الباليت":len(comparisons),
        "مجلد_النتائج":str(output_dir),
        "تنبيه_منهجي":"مؤشرات التشبع والتباين وصفية؛ لا تثبت وحدها حدوث بهتان تاريخي ولا تحدد التركيب الكيميائي للصبغات أو أصالة القطعة.",
    }
    zip_path=output_dir/"Heritage_Color_Studio_Results.zip"
    with zipfile.ZipFile(zip_path,"w",zipfile.ZIP_DEFLATED) as archive:
        for file in output_dir.rglob("*"):
            if file.is_file() and file!=zip_path:
                archive.write(file,file.relative_to(output_dir))
    status=f"اكتمل التحليل: {len(results)} صورة، وتم إنتاج {len(gallery_items)} مخرجًا بصريًا."
    return status,palette_table,spatial_table,comparison_table,gallery_items,report,str(zip_path)


THEME = gr.themes.Glass(
    primary_hue="amber",
    secondary_hue="stone",
    neutral_hue="slate",
)

with gr.Blocks(title="Heritage Color Studio") as demo:
    gr.HTML(HERO)
    gr.Markdown("<div class='section-title'>Image workspace</div><div class='subtle'>ارفع صورة واحدة على الأقل. الصورتان الثانية والثالثة اختياريتان. بعد رفع كل صورة، انقر على حدود القطعة لإضافة نقاط المضلع.</div>")
    slot_components=[]
    with gr.Tabs():
        tabs=[
            ("الصورة الأولى · إلزامية",1),
            ("الصورة الثانية · اختيارية",2),
            ("الصورة الثالثة · اختيارية",3),
        ]
        for label,index in tabs:
            with gr.Tab(label):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=1,min_width=280):
                        upload=gr.Image(label="رفع الصورة",type="filepath",sources=["upload"],height=230,interactive=True)
                        point_status=gr.Markdown("بانتظار رفع الصورة.")
                        with gr.Row():
                            finish_btn=gr.Button("إغلاق المضلع",variant="primary")
                            undo_btn=gr.Button("تراجع عن نقطة")
                            reset_btn=gr.Button("إعادة التحديد",variant="secondary")
                        gr.Markdown("**طريقة التحديد**\n\n1. انقر بالزر الأيسر حول حدود القطعة.\n2. استخدم التراجع لحذف آخر نقطة.\n3. اضغط إغلاق المضلع عند الانتهاء.")
                    with gr.Column(scale=2,min_width=400):
                        preview=gr.Image(label="معاينة الصورة — انقر لإضافة نقاط الحدود",type="numpy",interactive=True,height=480,image_mode="RGB")
                prepared_state=gr.State(None)
                points_state=gr.State([])
                closed_state=gr.State(False)
                upload.upload(prepare_uploaded_image,inputs=upload,outputs=[preview,prepared_state,points_state,closed_state,point_status])
                preview.select(add_polygon_point,inputs=[prepared_state,points_state,closed_state],outputs=[preview,points_state,closed_state,point_status],show_progress="hidden")
                finish_btn.click(finish_polygon,inputs=[prepared_state,points_state],outputs=[preview,closed_state,point_status],show_progress="hidden")
                undo_btn.click(undo_polygon_point,inputs=[prepared_state,points_state],outputs=[preview,points_state,closed_state,point_status],show_progress="hidden")
                reset_btn.click(reset_polygon,inputs=prepared_state,outputs=[preview,points_state,closed_state,point_status],show_progress="hidden")
                slot_components.extend([upload,prepared_state,points_state,closed_state])

    with gr.Row():
        run_button=gr.Button("Run Heritage Color Analysis",variant="primary",elem_id="run-analysis",scale=3)
        clear_button=gr.Button("Clear results",variant="secondary",scale=1)

    with gr.Column(elem_id="results-panel"):
        gr.Markdown("<div class='section-title'>Analysis results</div><div class='subtle'>النتائج العلمية والمرئية لكل صورة، مع مقارنة الباليت عند إدخال أكثر من صورة.</div>")
        status_output=gr.Markdown("ارفع الصور وحدد المضلع ثم ابدأ التحليل.")
        with gr.Tabs():
            with gr.Tab("Color palette"):
                palette_output=gr.Dataframe(label="Extracted color palette",interactive=False,wrap=True)
            with gr.Tab("Spatial distribution"):
                spatial_output=gr.Dataframe(label="Spatial color distribution",interactive=False,wrap=True)
            with gr.Tab("Palette comparison"):
                comparison_output=gr.Dataframe(label="Pairwise palette comparison",interactive=False,wrap=True)
            with gr.Tab("Visual reports"):
                gallery_output=gr.Gallery(label="Visualizations",columns=3,height="auto",object_fit="contain")
            with gr.Tab("Run summary"):
                report_output=gr.JSON(label="Run summary")
        download_output=gr.File(label="Download all results (ZIP)")

    run_button.click(
        run_web_analysis,inputs=slot_components,
        outputs=[status_output,palette_output,spatial_output,comparison_output,gallery_output,report_output,download_output],
        show_progress="full",
    )
    clear_button.click(
        lambda:("تم مسح النتائج.",None,None,None,[],None,None),
        outputs=[status_output,palette_output,spatial_output,comparison_output,gallery_output,report_output,download_output],
        show_progress="hidden",
    )


# ============================================================
# تشغيل Gradio وفتح ngrok من الملف نفسه
# ============================================================

if __name__ == "__main__":
    conf.get_default().auth_token = NGROK_AUTHTOKEN

    demo.queue(default_concurrency_limit=MAX_CONCURRENT_ANALYSES)
    demo.launch(
        server_name=SERVER_HOST,
        server_port=SERVER_PORT,
        share=False,
        show_error=True,
        prevent_thread_lock=True,
        auth=(WEB_USERNAME, WEB_PASSWORD),
        theme=THEME,
        css=CSS,
    )

    tunnel = ngrok.connect(addr=SERVER_PORT, proto="http")

    print("\n" + "=" * 72)
    print("HERITAGE COLOR STUDIO IS ONLINE")
    print("Public URL:", tunnel.public_url)
    print("Username:", WEB_USERNAME)
    print("Password: the password you entered in the settings section")
    print("Keep this Kaggle cell running while using the website.")
    print("Press Stop/Interrupt to close the website and tunnel.")
    print("=" * 72 + "\n")

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("Closing Heritage Color Studio...")
    finally:
        try:
            ngrok.disconnect(tunnel.public_url)
            ngrok.kill()
        finally:
            demo.close()
