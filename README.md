# Spatio-Temporal Flood Extent Forecasting for the Tonle Sap Lake & Mekong Basin

An applied Deep Learning and Geo-AI research project aimed at forecasting upcoming surface flood extent in Cambodia's Tonle Sap Lake and lower Mekong Basin using free, open satellite radar imagery and meteorological data.

---

## 1. Project Overview & Motivation

Seasonal flooding in Cambodia's Mekong Basin and Tonle Sap floodplain supports agriculture and fisheries, yet extreme floods threaten rural communities, infrastructure, and rice production. While existing remote-sensing studies in Cambodia largely focus on **static flood or crop mapping** (observing what is already flooded), this project targets **spatio-temporal forecasting**: predicting *where* water will expand or recede in the next satellite cycle (next-frame / ~12-day forecast).

### Core Research Question

> *How accurately can a lightweight spatio-temporal Deep Learning model (ConvLSTM / Spatio-Temporal U-Net) forecast the next-cycle flood extent across the Tonle Sap Lake and lower Mekong Basin using Sentinel-1 SAR imagery, CHIRPS rainfall, and terrain elevation (DEM), compared to persistence and simple linear baselines?*

---

## 2. Study Area & Data Sources

All primary datasets are **free and publicly accessible** without requiring field data collection:

| Data Layer | Source | Resolution / Cadence | Role in Model |
| :--- | :--- | :--- | :--- |
| **Surface Water / Flood Radar** | [Sentinel-1 SAR GRD](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S1_GRD) (via Google Earth Engine) | 10 m spatial, ~6–12 day revisit (VV/VH bands) | Primary dynamic input & target water mask (sees through monsoon clouds) |
| **Precipitation** | [CHIRPS Daily Rainfall](https://developers.google.com/earth-engine/datasets/catalog/UCSB-CHG_CHIRPS_DAILY) | ~5.5 km spatial, daily (aggregated to match SAR cycle) | Exogenous forcing feature driving runoff & flood expansion |
| **Terrain Elevation** | [SRTM DEM / MERIT DEM](https://developers.google.com/earth-engine/datasets/catalog/USGS_SRTMGL1_003) | 30 m–90 m spatial, static | Static topographic feature (low-lying areas flood first) |
| **Permanent Water Reference** | [JRC Global Surface Water](https://developers.google.com/earth-engine/datasets/catalog/JRC_GSW1_4_GlobalSurfaceWater) | 30 m spatial, static | Helps separate permanent lake/river from seasonal floodwater |
| **Validation Gauges (Optional)** | [Mekong River Commission (MRC) Data Portal](https://portal.mrcmekong.org/) | Daily water-level stations (e.g., Kratie, Kampong Cham, Prek Kdam) | Independent hydrological sanity check against predicted flood area |

*Note on Labels:* Because dense ground-truth flood polygons are rarely available in Cambodia, binary target water masks are derived from Sentinel-1 VH/VV backscatter using **Otsu thresholding** (plus permanent water handling). This should be explicitly documented as a satellite-derived label limitation in the paper.

---

## 3. Repository Structure

```text
tonlesap-flood-forecast/
├── data/
│   ├── raw/                  # Exported GeoTIFF patches from Google Earth Engine (gitignored)
│   ├── processed/            # Normalized numpy/tensor sequences (T x C x H x W)
│   └── mrc_stations/         # Optional CSV water-level time series for validation
├── gee/
│   └── export_sentinel1.js   # Google Earth Engine script to clip & export patches
├── notebooks/
│   ├── 01_preprocessing.ipynb
│   ├── 02_baselines.ipynb
│   ├── 03_train_convlstm.ipynb
│   └── 04_eval_and_maps.ipynb
├── src/
│   ├── __init__.py
│   ├── preprocessing.py      # Speckle filtering, Otsu water masking, sequence tiling
│   ├── dataset.py            # PyTorch Dataset for spatio-temporal patch sequences
│   ├── models.py             # Static U-Net & Spatio-Temporal ConvLSTM U-Net
│   └── metrics.py            # IoU, Dice, Precision, Recall, Changed-Pixel Acc, Bootstrap CIs
├── app/
│   └── app.py                # Lightweight Streamlit interactive flood forecast viewer
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 4. Methodology & Modeling Plan

### A. Preprocessing & Splitting

1. **Cloud-Penetrating SAR Filtering:** Filter Sentinel-1 `IW` mode (`VV`, `VH`) imagery over the Tonle Sap / lower Mekong ROI for monsoon seasons (May–November across 2018–2025).
2. **Speckle Reduction & Water Masking:** Apply a lightweight focal median filter to reduce radar speckle, then compute binary water masks using Otsu thresholding on the `VH` band (with JRC permanent water and slope guards).
3. **Patch Extraction:** Tile large GeoTIFFs into manageable `128x128` or `256x256` pixel patches so training fits comfortably on a free Google Colab T4 GPU.
4. **Chronological (Leakage-Free) Split:** Split strictly by **year**, never randomly by frame:
   * **Train:** 2018–2022
   * **Validation:** 2023
   * **Test:** 2024–2025

### B. Baselines & Deep Learning Models

* **Baseline 1 — Persistence Model:** Predicts that the flood extent at $t+1$ equals the last observed mask at $t$.
* **Baseline 2 — Static U-Net:** Predicts $t+1$ from only the single most recent frame $t$ (SAR, water mask, rainfall, DEM) without temporal recurrence.
* **Proposed Model — Spatio-Temporal ConvLSTM U-Net:** Takes a sequence of the last $k$ frames (e.g., $k=3$ SAR cycles + aggregated rainfall + static DEM) and predicts the binary flood probability map at $t+1$.

### C. Evaluation Metrics

* **Flood-Class IoU (Intersection over Union)** and **Dice / F1 Score** (primary spatial metrics).
* **Precision & Recall** (separating false alarms from missed flooded villages/fields).
* **Wet-Edge / Newly Flooded Accuracy:** Evaluating specifically on pixels that *changed* between $t$ and $t+1$ (proving the model beats simple persistence).
* **Confidence Intervals:** Paired bootstrap resampling across test scenes/patches.

---

## 5. Quick Start

### 1. Environment Setup

```bash
git clone <your-repo-url>
cd tonlesap-flood-forecast
python -m venv venv
# On Windows: venv\Scripts\activate
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Export Data via Google Earth Engine

1. Create a free non-commercial account at [earthengine.google.com](https://earthengine.google.com/).
2. Run `gee/export_sentinel1.js` in the GEE Code Editor to export aligned Sentinel-1 (`VV`, `VH`), CHIRPS rainfall, SRTM DEM, and JRC permanent water rasters to your Google Drive.
3. Download the exported GeoTIFFs into `data/raw/`.

### 3. Run the Pipeline

1. Open `notebooks/01_preprocessing.ipynb` (or call `src/preprocessing.py`) to generate water masks and chronological sequence patches in `data/processed/`.
2. Run `notebooks/02_baselines.ipynb` to record Persistence and Static U-Net validation scores.
3. Train the proposed model in `notebooks/03_train_convlstm.ipynb` (recommended on Google Colab T4 GPU).
4. Evaluate once on the held-out Test years and generate side-by-side flood maps in `notebooks/04_eval_and_maps.ipynb`.
5. Launch the interactive viewer:
   ```bash
   streamlit run app/app.py
   ```

---

## 6. Roadmap (8–10 Weeks)

* [ ] **Weeks 1–2:** Set up Google Earth Engine, define Tonle Sap / Mekong bounding box, and export 2018–2025 SAR + CHIRPS + DEM composites.
* [ ] **Weeks 3–4:** Clean data, apply speckle filtering + Otsu thresholding, build chronological Train/Val/Test patches.
* [ ] **Weeks 5–6:** Implement Persistence baseline, Static U-Net baseline, and ConvLSTM / Spatio-Temporal U-Net.
* [ ] **Weeks 7–8:** Evaluate on held-out Test years, run changed-pixel error analysis, and cross-check predicted flood area against MRC river-level trends.
* [ ] **Weeks 9–10:** Build a minimal interactive map demo (front-end) and draft the paper (Dataset → Results → Error Analysis → Intro/Abstract).

---

## 7. Key Risks & Mitigations

* **12-Day Revisit Gap:** Sentinel-1 does not capture daily flash floods. Frame the task explicitly as **next-cycle (~12-day) flood extent forecasting**, not daily flash-flood prediction.
* **Radar Noise / False Water:** Very flat dry fields or urban areas can mimic low backscatter. Mitigate with speckle filtering, DEM slope/elevation masking, and JRC permanent water layers.
* **Memory Limits:** Large full-basin rasters crash Colab RAM. Always tile into `128x128` or `256x256` patches during preprocessing.

---

## 8. License & Acknowledgments

* Research conducted at the Department of Information Technology Engineering (DITE), Royal University of Phnom Penh (RUPP).
* Satellite imagery courtesy of the European Space Agency (Copernicus Sentinel-1), CHIRPS (UCSB), NASA/USGS (SRTM), and JRC, accessed via Google Earth Engine.
