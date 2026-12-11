# 🧫 Colony Counter (Streamlit + Cellpose)

Upload photos of agar plates. [Cellpose](https://github.com/MouseLand/cellpose) segments every
colony, the app counts them and converts the counts to CFU/mL.

## Features
- Several plates at once, or a photo straight from the camera
- Automatic dish detection; the rim and the background are ignored
- Cellpose `cyto3` (default), `cyto2` or `nuclei` models, or your own fine-tuned model
- Automatic colony-size estimation, or set the diameter yourself
- Per-plate overlay, colony table (position, area, diameter, intensity) and size histogram
- CFU/mL per plate, with an editable dilution and volume, and flags for countable plates (30–300 colonies)
- One zip with the summary CSV, the per-plate CSVs and the overlay images

## Files
```
app.py                  the app
requirements.txt        Python packages (CPU-only PyTorch)
.streamlit/config.toml  theme and upload limit
```

## Run locally
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
The first count downloads the Cellpose weights (about 25 MB) into `~/.cellpose/models`.

## Deploy on Streamlit Community Cloud
1. Push these files to a GitHub repository, with `app.py` at the top level.
2. Go to <https://share.streamlit.io> → **Create app** → choose the repository, the branch and `app.py`.
3. Under **Advanced settings**, choose **Python 3.12**.
4. Deploy. The first build takes a few minutes because PyTorch is large.

Counting runs on the CPU. Expect about 5–20 s per plate at the default 1024 px working resolution.
Higher resolutions find smaller colonies but are slower.

## Which Cellpose version?
This app uses **Cellpose 3** (`cyto3`). Its model is about 25 MB and runs fine on a CPU, so it fits
on free hosting. Cellpose 4 (Cellpose-SAM) is more accurate on unusual images, but its model is
about 1.2 GB and it needs a GPU to run at a usable speed. To switch to it on a GPU machine,
change `cellpose>=3.1,<4` to `cellpose>=4` in `requirements.txt`. Then use
`models.CellposeModel(gpu=True)` in `load_builtin_model`. That class returns 3 values from
`eval`, not 4.

Licence note: the Cellpose code is BSD-3. The Cellpose-SAM training data is CC-BY-NC, so use
that model for non-commercial work only.

## Tuning
See the **How it works & tips** tab in the app. In short:
- Colonies missed → lower *cell probability threshold* or raise the working resolution
- Touching colonies merged → turn off auto size and enter the colony diameter
- Rim counted → increase *ignore rim*

## Citation
Stringer, Wang, Michaelos & Pachitariu (2021). Cellpose: a generalist algorithm for cellular
segmentation. *Nature Methods* 18, 100–106.
Stringer & Pachitariu (2025). Cellpose3: one-click image restoration for improved cellular
segmentation. *Nature Methods* 22, 592–599.
