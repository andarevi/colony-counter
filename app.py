"""
Colony Counter — Streamlit + Cellpose
Upload photos of agar plates, segment every colony with Cellpose, count them,
and turn counts into CFU/mL.

Run locally:   streamlit run app.py
"""

import io
import zipfile

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

# ---------------------------------------------------------------------------
# Page setup (must be the first Streamlit call)
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Colony Counter", page_icon="🧫", layout="wide")

st.markdown(
    """
    <style>
      .block-container {padding-top: 2rem; max-width: 1300px;}
      div[data-testid="stMetricValue"] {font-size: 2.1rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

BUILTIN_MODELS = {
    "cyto3 (recommended)": "cyto3",
    "cyto2": "cyto2",
    "nuclei (small, round objects)": "nuclei",
}


# ---------------------------------------------------------------------------
# Model loading (cached: loaded once per server, shared by all users)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading Cellpose model (first run downloads ~25 MB)…")
def load_builtin_model(model_type: str):
    from cellpose import models

    # models.Cellpose = segmentation network + size model, so diameter=0 can
    # estimate the colony size automatically.
    return models.Cellpose(gpu=False, model_type=model_type)


@st.cache_resource(show_spinner="Loading custom Cellpose model…")
def load_custom_model(model_bytes: bytes):
    import tempfile

    from cellpose import models

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix="_cellpose_model")
    tmp.write(model_bytes)
    tmp.close()
    return models.CellposeModel(gpu=False, pretrained_model=tmp.name)


# ---------------------------------------------------------------------------
# Image helpers (plain Python — no Streamlit calls)
# ---------------------------------------------------------------------------
def read_image(file_bytes: bytes) -> np.ndarray:
    """Read any common image format as RGB uint8, honouring phone EXIF rotation."""
    img = Image.open(io.BytesIO(file_bytes))
    img = ImageOps.exif_transpose(img).convert("RGB")
    return np.asarray(img)


def resize_max_side(img: np.ndarray, max_side: int):
    h, w = img.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        img = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    return img, scale


def find_plate(gray: np.ndarray):
    """Locate the Petri dish as a circle (cx, cy, r). Falls back to a centred circle."""
    h, w = gray.shape
    small_scale = 512 / max(h, w)
    small = cv2.resize(gray, (round(w * small_scale), round(h * small_scale)))
    small = cv2.medianBlur(small, 5)
    m = min(small.shape)
    circles = cv2.HoughCircles(
        small, cv2.HOUGH_GRADIENT, dp=1.5, minDist=m,
        param1=80, param2=40, minRadius=int(0.30 * m), maxRadius=int(0.60 * m),
    )
    if circles is not None:
        cx, cy, r = max(circles[0], key=lambda c: c[2])  # largest circle = the dish
        return cx / small_scale, cy / small_scale, r / small_scale, True
    return w / 2, h / 2, 0.48 * min(h, w), False


def preprocess(rgb: np.ndarray, channel: str, clahe: bool) -> np.ndarray:
    if channel == "Grayscale":
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    else:
        gray = rgb[:, :, {"Red": 0, "Green": 1, "Blue": 2}[channel]].copy()
    if clahe:
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    return gray


def colony_table(masks: np.ndarray, gray: np.ndarray, scale: float) -> pd.DataFrame:
    """One row per colony; coordinates and sizes are given in ORIGINAL image pixels."""
    n = int(masks.max())
    if n == 0:
        return pd.DataFrame(columns=["colony", "x", "y", "area_px", "diameter_px", "mean_intensity"])
    flat = masks.ravel()
    ys, xs = np.indices(masks.shape)
    area = np.bincount(flat, minlength=n + 1)[1:]
    sx = np.bincount(flat, weights=xs.ravel(), minlength=n + 1)[1:]
    sy = np.bincount(flat, weights=ys.ravel(), minlength=n + 1)[1:]
    si = np.bincount(flat, weights=gray.ravel().astype(np.float64), minlength=n + 1)[1:]
    keep = area > 0
    area, sx, sy, si = area[keep], sx[keep], sy[keep], si[keep]
    area_orig = area / scale**2
    return pd.DataFrame({
        "colony": np.arange(1, len(area) + 1),
        "x": np.round(sx / area / scale).astype(int),
        "y": np.round(sy / area / scale).astype(int),
        "area_px": np.round(area_orig, 1),
        "diameter_px": np.round(2 * np.sqrt(area_orig / np.pi), 1),
        "mean_intensity": np.round(si / area, 1),
    })


def filter_masks(masks, plate_mask, min_area, max_area):
    """Drop masks outside the plate or outside the size range, then relabel 1..N."""
    n = int(masks.max())
    if n == 0:
        return masks
    flat = masks.ravel()
    area = np.bincount(flat, minlength=n + 1)
    inside = np.bincount(flat, weights=plate_mask.ravel().astype(np.float64), minlength=n + 1)
    ok = (area >= min_area) & (area <= max_area) & (inside >= 0.5 * area)
    ok[0] = False
    lut = np.zeros(n + 1, dtype=np.int32)
    lut[ok] = np.arange(1, ok.sum() + 1)
    return lut[masks]


def draw_overlay(rgb, masks, plate, show_numbers, df_small):
    out = rgb.copy()
    # Fill each colony lightly, then draw its outline
    if masks.max() > 0:
        tint = out.copy()
        tint[masks > 0] = (0, 200, 255)
        out = cv2.addWeighted(tint, 0.25, out, 0.75, 0)
        edges = (masks != np.roll(masks, 1, axis=0)) | (masks != np.roll(masks, 1, axis=1))
        out[edges & (masks > 0)] = (0, 255, 0)
    cx, cy, r = plate
    cv2.circle(out, (int(cx), int(cy)), int(r), (255, 80, 80), 2, cv2.LINE_AA)
    if show_numbers:
        fs = max(0.3, min(out.shape[:2]) / 2500)
        for _, row in df_small.iterrows():
            cv2.putText(out, str(int(row.colony)), (int(row.x) + 3, int(row.y) - 3),
                        cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 0), 1, cv2.LINE_AA)
    return out


@st.cache_data(show_spinner=False, max_entries=50)
def count_plate(file_bytes: bytes, model_key: str, custom_bytes, p: dict):
    """Full pipeline for one image. Cached on (image, model, settings)."""
    rgb_full = read_image(file_bytes)
    rgb, scale = resize_max_side(rgb_full, p["max_side"])
    gray = preprocess(rgb, p["channel"], p["clahe"])

    # --- plate mask -------------------------------------------------------
    h, w = gray.shape
    if p["plate_mode"] == "Auto-detect dish":
        cx, cy, r, found = find_plate(gray)
    elif p["plate_mode"] == "Centred circle":
        cx, cy, r, found = w / 2, h / 2, 0.5 * min(h, w), True
    else:
        cx, cy, r, found = w / 2, h / 2, float(np.hypot(w, h)), True
    r *= 1 - p["rim_pct"] / 100
    plate_mask = np.zeros((h, w), np.uint8)
    cv2.circle(plate_mask, (int(cx), int(cy)), int(r), 1, -1)

    # Grey out everything outside the plate so the rim/background is not segmented
    seg_in = gray.copy()
    if p["plate_mode"] != "Whole image":
        seg_in[plate_mask == 0] = int(np.median(gray[plate_mask == 1]))

    # --- Cellpose ---------------------------------------------------------
    if custom_bytes is not None:
        model = load_custom_model(custom_bytes)
        masks, _, _ = model.eval(
            seg_in, channels=[0, 0], diameter=p["diameter"] or None, invert=p["invert"],
            flow_threshold=p["flow_threshold"], cellprob_threshold=p["cellprob_threshold"],
            min_size=p["min_area"],
        )
        diam_used = p["diameter"] or model.diam_mean
    else:
        model = load_builtin_model(model_key)
        masks, _, _, diam_used = model.eval(
            seg_in, channels=[0, 0], diameter=p["diameter"], invert=p["invert"],
            flow_threshold=p["flow_threshold"], cellprob_threshold=p["cellprob_threshold"],
            min_size=p["min_area"],
        )
    masks = filter_masks(masks.astype(np.int32), plate_mask, p["min_area"], p["max_area"])

    df_small = colony_table(masks, gray, 1.0)          # resized-image coords for drawing
    df = colony_table(masks, gray, scale)              # original-image coords for export
    overlay = draw_overlay(rgb, masks, (cx, cy, r), p["numbers"], df_small)
    return {
        "rgb": rgb, "overlay": overlay, "df": df, "count": len(df),
        "diameter": float(np.atleast_1d(diam_used)[0]), "plate_found": found,
        "size": rgb_full.shape[:2], "work_size": rgb.shape[:2],
    }


def png_bytes(rgb: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return buf.tobytes()


# ---------------------------------------------------------------------------
# Sidebar = settings
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Segmentation")
    model_label = st.selectbox("Cellpose model", list(BUILTIN_MODELS), index=0)
    custom = st.file_uploader("…or your own fine-tuned Cellpose model", type=None,
                              help="A model file saved from the Cellpose GUI or cellpose.train.")
    auto_diam = st.checkbox("Estimate colony size automatically", value=True,
                            help="Uses Cellpose's size model. Turn off if counts look wrong.")
    diameter = 0.0
    if not auto_diam:
        diameter = float(st.number_input("Typical colony diameter (px, working image)", 3, 300, 25))
    flow_threshold = st.slider("Flow threshold", 0.0, 3.0, 0.4, 0.1,
                               help="Higher → accept more (less regular) shapes.")
    cellprob_threshold = st.slider("Cell probability threshold", -6.0, 6.0, 0.0, 0.5,
                                   help="Lower → find fainter colonies; higher → stricter.")
    invert = st.checkbox("Colonies darker than agar", value=False)

    st.header("Image")
    max_side = st.select_slider("Working resolution (longest side, px)",
                                [512, 768, 1024, 1280, 1600, 2048], value=1024,
                                help="Bigger = finds smaller colonies but slower.")
    channel = st.selectbox("Channel", ["Grayscale", "Red", "Green", "Blue"])
    clahe = st.checkbox("Boost local contrast (CLAHE)", value=False)

    st.header("Plate & filtering")
    plate_mode = st.radio("Plate area", ["Auto-detect dish", "Centred circle", "Whole image"])
    rim_pct = st.slider("Ignore rim (% of radius)", 0, 30, 6)
    min_area = st.number_input("Min colony area (px, working image)", 1, 5000, 15)
    max_area = st.number_input("Max colony area (px, working image)", 10, 500000, 20000)
    numbers = st.checkbox("Number colonies on the image", value=False)

    st.header("CFU calculation")
    default_dilution = st.number_input("Dilution factor (e.g. 10⁻⁴ → 10000)", 1.0, 1e12, 1.0, format="%g")
    default_volume = st.number_input("Volume plated (mL)", 0.001, 10.0, 0.1, format="%g")

params = dict(
    diameter=diameter, flow_threshold=flow_threshold, cellprob_threshold=cellprob_threshold,
    invert=invert, max_side=max_side, channel=channel, clahe=clahe, plate_mode=plate_mode,
    rim_pct=rim_pct, min_area=int(min_area), max_area=int(max_area), numbers=numbers,
)
custom_bytes = custom.getvalue() if custom is not None else None

# ---------------------------------------------------------------------------
# Main area
# ---------------------------------------------------------------------------
st.title("🧫 Colony Counter")
st.caption("Cellpose segments each colony on your plate photos; the app counts them and converts to CFU/mL.")

tab_count, tab_help = st.tabs(["Count plates", "How it works & tips"])

with tab_count:
    files = st.file_uploader("Plate images", type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"],
                             accept_multiple_files=True)
    with st.expander("…or take a photo with your camera"):
        cam = st.camera_input("Plate photo")

    images = [(f.name, f.getvalue()) for f in (files or [])]
    if cam is not None:
        images.append(("camera.jpg", cam.getvalue()))

    if not images:
        st.info("Upload one or more plate photos to start. Tip: photograph plates from directly "
                "above on a dark, matte background, without glare.")
        st.stop()

    results = {}
    progress = st.progress(0.0, text="Counting…")
    for i, (name, data) in enumerate(images):
        progress.progress(i / len(images), text=f"Segmenting {name} ({i + 1}/{len(images)})…")
        try:
            results[name] = count_plate(data, BUILTIN_MODELS[model_label], custom_bytes, params)
        except Exception as e:  # keep going with the other plates
            st.error(f"{name}: {e}")
    progress.empty()

    # --- Summary over all plates -----------------------------------------
    st.subheader("Summary")
    summary = pd.DataFrame({
        "image": list(results),
        "colonies": [r["count"] for r in results.values()],
        "dilution_factor": default_dilution,
        "volume_mL": default_volume,
    })
    summary = st.data_editor(
        summary, hide_index=True, width="stretch",
        disabled=["image", "colonies"],
        column_config={
            "dilution_factor": st.column_config.NumberColumn("dilution factor", format="%g"),
            "volume_mL": st.column_config.NumberColumn("volume plated (mL)", format="%g"),
        },
        key="summary_editor",
    )
    summary["CFU_per_mL"] = summary["colonies"] * summary["dilution_factor"] / summary["volume_mL"]
    summary["countable_30_300"] = summary["colonies"].between(30, 300)

    c1, c2, c3 = st.columns(3)
    c1.metric("Plates", len(summary))
    c2.metric("Total colonies", int(summary["colonies"].sum()))
    countable = summary[summary["countable_30_300"]]
    c3.metric("Mean CFU/mL (30–300 plates)",
              f"{countable['CFU_per_mL'].mean():.3g}" if len(countable) else "–")
    st.dataframe(
        summary[["image", "colonies", "CFU_per_mL", "countable_30_300"]],
        hide_index=True, width="stretch",
        column_config={
            "CFU_per_mL": st.column_config.NumberColumn("CFU/mL", format="%.3g"),
            "countable_30_300": st.column_config.CheckboxColumn("countable (30–300)"),
        },
    )

    # Zip with everything
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("summary.csv", summary.to_csv(index=False))
        for name, r in results.items():
            stem = name.rsplit(".", 1)[0]
            z.writestr(f"{stem}_colonies.csv", r["df"].to_csv(index=False))
            z.writestr(f"{stem}_overlay.png", png_bytes(r["overlay"]))
    st.download_button("⬇️ Download all results (zip)", zbuf.getvalue(), "colony_counts.zip",
                       "application/zip", type="primary")

    # --- Per-plate detail -------------------------------------------------
    st.subheader("Plates")
    for name, r in results.items():
        with st.expander(f"{name} — {r['count']} colonies", expanded=len(results) == 1):
            m1, m2, m3 = st.columns(3)
            m1.metric("Colonies", r["count"])
            m2.metric("Diameter given to Cellpose (px, working image)", f"{r['diameter']:.0f}")
            m3.metric("Median colony diameter (px, original)",
                      f"{r['df']['diameter_px'].median():.0f}" if r["count"] else "–")
            if params["plate_mode"] == "Auto-detect dish" and not r["plate_found"]:
                st.warning("Dish edge not found — used a centred circle. "
                           "Switch 'Plate area' if colonies near the rim are missed.")
            left, right = st.columns(2)
            left.image(r["rgb"], caption="Original", width="stretch")
            right.image(r["overlay"], caption="Detected colonies (green outlines, red = plate area)",
                        width="stretch")
            if r["count"]:
                counts, edges = np.histogram(r["df"]["diameter_px"], bins=15)
                hist = pd.DataFrame({"diameter (px)": np.round((edges[:-1] + edges[1:]) / 2, 1),
                                     "colonies": counts}).set_index("diameter (px)")
                st.caption("Colony size distribution (diameter in original-image px)")
                st.bar_chart(hist, height=180, width="stretch", color="#2E7D32")
            with st.popover("Colony table"):
                st.dataframe(r["df"], hide_index=True, width="stretch")
            stem = name.rsplit(".", 1)[0]
            d1, d2 = st.columns(2)
            d1.download_button("CSV", r["df"].to_csv(index=False), f"{stem}_colonies.csv",
                               "text/csv", key=f"csv_{name}")
            d2.download_button("Overlay PNG", png_bytes(r["overlay"]), f"{stem}_overlay.png",
                               "image/png", key=f"png_{name}")

with tab_help:
    st.markdown(
        """
### Pipeline
1. **Load & resize** – the photo is rotated using its EXIF tag and scaled so its longest side
   equals the *working resolution*.
2. **Find the plate** – a Hough circle transform finds the dish; everything outside it (minus
   the rim you choose to ignore) is greyed out so reflections on the rim aren't counted.
3. **Segment with Cellpose** – Cellpose predicts, for every pixel, the probability of belonging
   to an object and a *flow field* pointing to the object's centre. Pixels whose flows converge
   on the same point form one mask, which is how touching colonies get split.
4. **Filter & count** – masks that are too small, too large or outside the plate are dropped.
   The count is the number of remaining masks.
5. **CFU/mL** = colonies × dilution factor ÷ volume plated (mL). Plates with 30–300 colonies are
   flagged as countable and used for the mean.

### Tips when counts look wrong
| Problem | Try |
|---|---|
| Many colonies missed | Lower *cell probability threshold*; increase *working resolution*; turn on CLAHE |
| Touching colonies merged | Turn off auto size and set the diameter to a single colony's size |
| One colony split into several | Increase the diameter; lower *flow threshold* |
| Rim / labels counted | Increase *ignore rim*; check the red circle sits on the dish |
| Dark colonies on light agar | Tick *colonies darker than agar* |

The size settings are in **working-image pixels** (after resizing), because that is what
Cellpose sees. The exported table converts back to original-image pixels.

### Your own model
If the built-in models struggle with your plates, annotate a few plates in the Cellpose GUI
(`pip install "cellpose[gui]"`, then `cellpose`), train a model there, and upload the model file
in the sidebar.

*Cellpose: Stringer et al., Nature Methods 2021; Stringer & Pachitariu, Nature Methods 2025.*
        """
    )
