# Heritage Color Analysis

A Python workflow for analyzing the color composition and spatial distribution of cultural heritage objects from photographs.

**Current target:** Kaggle / Jupyter Notebook.  
**Later deployment target:** Hugging Face Spaces using a Gradio browser-based polygon selector.

## Project structure

```text
Heritage-Color-Analysis/
├── main.py
├── config.py
├── requirements.txt
├── README.md
└── heritage_color_analysis/
    ├── __init__.py
    ├── arabic_utils.py
    ├── image_processing.py
    ├── color_analysis.py
    ├── spatial_analysis.py
    ├── visualizations.py
    ├── pipeline.py
    └── main_runner.py
```

## Features

- One required image and up to two optional additional images.
- Interactive polygon selection to define the artifact region and exclude the surrounding background.
- One CLAHE and sharpening pass on a separate preview copy.
- Palette extraction from the original color-managed image, not the enhanced preview.
- Up to 20 color clusters using MiniBatchKMeans in CIELAB.
- RGB, HSV-derived, CIELAB and chroma-related measurements.
- Spatial analysis across six zones and a configurable 4×4 grid.
- Pairwise CIEDE2000 difference, luminance contrast and hue-angle difference.
- Color dominance and normalized Shannon entropy.
- Palette, color-property, spatial, contrast, background and chroma visualizations.
- CSV and JSON exports.
- Pairwise palette matching between two or three input images using the Hungarian assignment algorithm.

## Run in Kaggle

1. Clone the repository in a Kaggle notebook:

   ```bash
   !git clone https://github.com/islamali664011/Heritage-Color-Analysis.git
   ```

2. Install dependencies:

   ```python
   %pip install -r Heritage-Color-Analysis/requirements.txt
   ```

3. Edit `config.py` and set the image paths:

   ```python
   IMAGE_PATH_1 = "/kaggle/input/your-dataset/image1.jpg"
   IMAGE_PATH_2 = None
   IMAGE_PATH_3 = None
   ```

4. Run the project from the repository directory:

   ```python
   %cd /kaggle/working/Heritage-Color-Analysis
   %run main.py
   ```

The runner enables the `ipympl` widget backend before importing the plotting modules.

## Polygon controls

- Left click: add a polygon vertex.
- Right click: remove the most recently added vertex.
- Enter: finish the polygon.
- At least three points are required.

The resulting binary mask is used to exclude pixels outside the polygon from palette and spatial calculations.

## Output

The default output directory is:

`/kaggle/working/تحليل_ألوان_التراث`

It contains original and enhanced-preview images, polygon masks, quantized color maps, visualization PNGs, CSV data tables, and JSON reports.

## Methodological notes

- Enhancement affects only the preview copy. Color extraction uses the original image after orientation and ICC color handling.
- The configured number of colors is a maximum of 20. Fewer clusters may be returned if the sampled region does not contain enough distinct color values.
- Low chroma is a descriptive measurement, not proof of historical fading.
- A photograph alone cannot establish pigment chemistry, artifact authenticity, or historical color change.
- Palette comparison is descriptive and does not prove that the images depict the same object.

## License

No license has been added. Add a license file before specifying reuse permissions.
