# Beyond the Pixel
### Investigating Spatial Context in Satellite-Based Land-Cover Classification

## Overview

Beyond the Pixel is a Python-based geospatial research platform designed to investigate whether incorporating spatial context from neighbouring pixels can improve land-cover classification in fragmented agricultural landscapes. Using satellite-derived spectral information and spatial features, the project compares a spectral-only classification approach (Model A) with a spatial-context-enhanced approach (Model B). Its initial study focuses on a synthetic fragmented smallholder benchmark representing an agricultural landscape in Jehanabad District, Bihar, India. The platform provides an interactive environment for exploring satellite-style raster layers, vegetation and land-surface indices, neighbourhood statistics, classification outputs and spatial patterns. Its intended users include students, researchers and anyone interested in remote sensing, agricultural landscapes and geospatial machine learning. Rather than treating classification accuracy as the only measure of success, Beyond the Pixel aims to make model behaviour interpretable by allowing users to inspect individual pixels, examine spectral signatures, compare model performance and investigate spatial errors.

## Features

- **Raster Explorer:** Explore true-colour and false-colour composites, NDVI, MNDWI, NDBI and BSI layers.
- **Spatial Context Analysis:** Inspect local NDVI variability, Sobel edge magnitude and GLCM texture features.
- **Pixel Inspector:** Examine a selected pixel's coordinates, reference class, spectral signature and associated spatial features.
- **Model Comparison:** Compare spectral-only and spatial-context-enhanced classification approaches.
- **Spatial Evaluation:** Examine geographically separated training and held-out test blocks.
- **Error Analysis:** Investigate misclassifications, disagreements between models and class-specific performance.
- **Research Documentation:** Explain the data, processing workflow, feature engineering and experimental methodology.

## Current Benchmark and Limitations

The current interface displays a synthetic benchmark with five land-cover classes and demonstration F1 scores of 83.1% for Model A and 88.7% for Model B. These values are illustrative benchmark outputs and must not be interpreted as validated findings from real satellite observations of Jehanabad. The current demonstration does not, by itself, establish that spatial context improves classification on real agricultural data. Further validation is required using documented satellite imagery, reliable reference labels, geographically independent evaluation and reproducible experiments. Particular attention must be given to spatial data leakage, class imbalance, cloud and invalid-pixel masking, differences in native spectral-band resolutions, resampling choices and the reliability of reference classifications. The synthetic benchmark, its generation process and its relationship to any real-world observations must be clearly documented. Results should only be described as real-world findings after the complete pipeline has been tested on appropriate real data.

## Technology

The research pipeline is developed in Python, using geospatial processing, numerical analysis, machine learning and visualisation tools. The platform is designed to separate the underlying research workflow from its interactive interface, allowing the analysis to be reproduced independently of the website.

## Research Objective

The central question is whether local spatial information provides a measurable advantage over spectral information alone when classifying fragmented agricultural landscapes, and under what conditions that advantage occurs. The project also investigates where spatial features introduce errors or fail to improve classification. Its goal is not to assume that a more complex model is better, but to understand the role and limitations of spatial context in satellite-based environmental analysis.
