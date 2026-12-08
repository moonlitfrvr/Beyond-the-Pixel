# Beyond the Pixel

### Spatial Context in Satellite-Based Land-Cover Classification

## Overview

Beyond the Pixel is an interactive geospatial platform exploring whether information from neighbouring pixels can improve land-cover classification in fragmented agricultural landscapes. Focusing on a proposed study of Jehanabad, Bihar, the project compares spectral-only classification (Model A) with spatial-context-enhanced classification (Model B).

Users can explore satellite-style raster layers, inspect spectral signatures, examine spatial features and visualise classification patterns.

## Research Question

Does incorporating spatial context improve land-cover classification compared with using spectral information alone?

## Key Features

- **Raster Explorer:** Visualise RGB, false-colour, NDVI, MNDWI, NDBI and BSI layers.
- **Spatial Analysis:** Explore local variability, edge magnitude and texture features.
- **Pixel Inspector:** Examine individual pixel coordinates, spectral signatures and reference classes.
- **Model Comparison:** Explore the proposed spectral-only and spatial-context approaches.
- **Spatial Evaluation:** Visualise training and held-out test regions.

## Methodology

- **Model A:** Spectral bands and derived indices.
- **Model B:** Model A features plus neighbourhood statistics, Sobel edge magnitude and GLCM texture.

The planned evaluation uses geographically separated test regions and metrics including accuracy, precision, recall and F1-score.

## Data

Planned sources:

- Sentinel-2 multispectral imagery.
- ESA WorldCover land-cover data.
- Independently verified reference labels.

## Current Status

The current interface uses a synthetic five-class benchmark. Displayed F1 scores (83.1% for Model A and 88.7% for Model B) are illustrative, not validated results from real satellite observations.

The repository currently contains a TypeScript, React and Vite frontend. The Python-based geospatial processing and machine-learning pipeline is planned.

## Technology

- **Current:** TypeScript, React, Vite, Tailwind CSS.
- **Planned:** Python, Rasterio, GeoPandas, NumPy, scikit-learn and Matplotlib.

## Run Locally

```bash
git clone https://github.com/moonlitfrvr/Beyond-the-Pixel.git
cd Beyond-the-Pixel
npm install
npm run dev
```

## Roadmap

- [ ] Integrate real satellite imagery.
- [ ] Develop the Python research pipeline.
- [ ] Implement and validate both models.
- [ ] Complete spatial error analysis.
- [ ] Publish reproducible experimental results.

**Author:** Apanshula Ani
