# Heritage Color Analysis

A modular color-analysis workflow for cultural heritage photographs, with a Kaggle notebook edition and a browser-based Gradio web edition.

## Project structure

```text
Heritage-Color-Analysis/
├── main.py
├── web_app.py
├── run_ngrok.py
├── config.py
├── requirements.txt
├── README.md
└── heritage_color_analysis/
    ├── __init__.py
    ├── config.py
    ├── arabic_utils.py
    ├── image_processing.py
    ├── color_analysis.py
    ├── spatial_analysis.py
    ├── visualizations.py
    ├── pipeline.py
    └── main_runner.py
```

## Features

- One required image and up to two optional images.
- Interactive polygon selection in the browser or in the Kaggle notebook.
- CLAHE and sharpening are applied once to a separate preview copy.
- The unenhanced, color-managed image is used for color extraction.
- Up to 20 MiniBatchKMeans color clusters in CIELAB.
- Color properties, spatial zones, 4×4 grid distribution, pairwise CIEDE2000, luminance contrast, hue-angle difference, color dominance and normalized Shannon entropy.
- Visual reports, CSV tables and JSON reports.
- Optional pairwise palette comparison for two or three images.

## Kaggle edition

1. Clone this repository in a Kaggle notebook.
2. Install the dependencies:
   `%pip install -r requirements.txt`
3. Set IMAGE_PATH_1, IMAGE_PATH_2 and IMAGE_PATH_3 in config.py.
4. Run `%run main.py`.

## Web edition

The web interface is `web_app.py`. It uses Gradio 6 and a browser-side click workflow to define polygon vertices. Upload one to three images, click around each artifact boundary, close each polygon, and run the analysis. The interface provides palette and spatial tables, visual reports, a run summary, and a ZIP archive of all outputs.

Run locally with:

```bash
python web_app.py
```

## Run through ngrok

Install requirements and configure these environment variables or Kaggle Secrets:

- `NGROK_AUTHTOKEN`: your ngrok authtoken.
- `WEB_USERNAME`: username required to open the public page.
- `WEB_PASSWORD`: password required to open the public page.

In Kaggle, add them under **Add-ons → Secrets**. Then run:

```bash
python run_ngrok.py
```

The launcher creates an authenticated Gradio page and an ngrok HTTP tunnel. Keep the notebook session running while using the public URL. Stop the cell to close the tunnel.

## Methodological notes

- The enhanced preview is not used for palette extraction.
- Twenty is the maximum requested cluster count; fewer may be returned if the selected region has insufficient distinct sampled colors.
- Low chroma is descriptive and does not prove historical fading.
- A photograph alone cannot identify pigment chemistry or establish authenticity.
- Palette matching is descriptive and does not prove that two photographs depict the same object.

## License

No license has been specified. Add a license file before granting reuse permissions.
