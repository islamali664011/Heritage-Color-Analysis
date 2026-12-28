# Heritage Color Analysis

A visual-first workflow for analyzing the color composition and spatial distribution of cultural heritage photographs. All analysis findings are presented as complete visual boards and color images rather than text tables or JSON reports.

## Project structure

- \`main.py\`: Kaggle/Jupyter notebook edition.
- \`kaggle_web_app.py\`: single-file Gradio 6 web interface and ngrok launcher.
- \`config.py\`: image and analysis settings for the notebook edition.
- \`requirements.txt\`: dependencies.
- \`heritage_color_analysis/\`: modular color-analysis engine used by both editions.

## Visual results

Every result is a rendered image:

- Original image beside its color-quantized version.
- Main color palette with proportional color areas and percentages.
- Individual color cards containing the swatch, HEX/RGB values, and visual property bars.
- Zone-based palette distribution.
- 4×4 spatial color map.
- Color-difference, hue-separation, and luminance-contrast maps.
- Object/background color comparison.
- Chroma distribution map with low, medium, and high chroma color swatches.
- Pairwise palette-comparison boards when multiple images are supplied.

The web page displays complete result images directly in a single-column, full-width gallery. No result tables or JSON/CSV reports are displayed or exported. An optional ZIP download is available for anyone who wants a copy; it contains the PNG result images only.

## Web edition — Kaggle + ngrok

The web edition is consolidated into one file: \`kaggle_web_app.py\`. There is no separate \`web_app.py\` or \`run_ngrok.py\`.

1. Clone the project and enter the folder:

   \`\`\`python
   !git clone https://github.com/islamali664011/Heritage-Color-Analysis.git
   %cd /kaggle/working/Heritage-Color-Analysis
   \`\`\`

2. Install dependencies:

   \`\`\`python
   %pip install -r requirements.txt
   \`\`\`

3. Open \`kaggle_web_app.py\` and edit these three values at the top:

   \`\`\`python
   NGROK_AUTHTOKEN = "YOUR_NGROK_AUTHTOKEN"
   WEB_USERNAME = "choose-your-username"
   WEB_PASSWORD = "choose-a-strong-password"
   \`\`\`

   The username and password are chosen by the project owner. The ngrok token is obtained from the user's ngrok account. Never commit a real ngrok token to this public repository.

4. Start the complete web app and tunnel:

   \`\`\`python
   %run kaggle_web_app.py
   \`\`\`

Keep the Kaggle cell running while using the website.

## Web interface

- One required image and up to two optional images.
- Browser-based polygon selection for each image.
- Add points, undo the last point, reset, and close the polygon.
- One-pass enhanced preview while keeping original pixels for palette extraction.
- Full-width visual result gallery, plus optional ZIP download containing PNG images only.

## Methodological notes

Twenty colors is the requested maximum. The algorithm may return fewer clusters if the selected region contains insufficient distinct sampled colors. Low chroma is descriptive, not proof of historical fading. A photograph alone cannot identify pigment chemistry or prove artifact authenticity.

## License

No license has been specified yet.
