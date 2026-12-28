# Heritage Color Analysis

A modular workflow for analyzing the color composition and spatial distribution of cultural heritage photographs.

## Project structure

- `main.py`: Kaggle/Jupyter notebook edition.
- `kaggle_web_app.py`: **single-file Gradio 6 web interface and ngrok launcher**.
- `config.py`: image and analysis settings for the notebook edition.
- `requirements.txt`: dependencies.
- `heritage_color_analysis/`: modular color-analysis engine used by both editions.

## Web edition — Kaggle + ngrok

The web edition is consolidated into one file: `kaggle_web_app.py`. There is no separate `web_app.py` or `run_ngrok.py`.

1. Clone the project and enter the folder:

   ```python
   !git clone https://github.com/islamali664011/Heritage-Color-Analysis.git
   %cd /kaggle/working/Heritage-Color-Analysis
   ```

2. Install the dependencies:

   ```python
   %pip install -r requirements.txt
   ```

3. Open `kaggle_web_app.py` and edit these three values at the top:

   ```python
   NGROK_AUTHTOKEN = "YOUR_NGROK_AUTHTOKEN"
   WEB_USERNAME = "choose-your-username"
   WEB_PASSWORD = "choose-a-strong-password"
   ```

   The username and password are chosen by the project owner. The ngrok token is obtained from the user's ngrok account. **Never commit a real ngrok token to this public repository.**

4. Start the complete web app and tunnel with one command:

   ```python
   %run kaggle_web_app.py
   ```

The script starts Gradio on port 7860, opens the ngrok tunnel, and prints the public URL. Keep the Kaggle cell running while using the site.

## Web interface features

- One required image and up to two optional images.
- Browser-based polygon selection for each image.
- Add points, undo the last point, reset, and close the polygon.
- One-pass enhanced preview while keeping original pixels for palette extraction.
- Palette extraction, spatial analysis, contrast metrics, visualizations, CSV/JSON exports, and ZIP download.
- Password-protected Gradio page.

## Kaggle notebook edition

The original modular notebook workflow remains available through `main.py` and the image paths in `config.py`.

## Methodological notes

Twenty colors is the requested maximum. The algorithm may return fewer clusters if the selected region contains insufficient distinct sampled colors. Low chroma is descriptive, not proof of historical fading. A photograph alone cannot identify pigment chemistry or prove artifact authenticity.

## License

No license has been specified yet.
