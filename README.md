# Field of View (FoV) Prediction for 360° Video Streaming

This repository contains the complete codebase for my MSc thesis project at **University College Cork**, focusing on **predicting user viewports in 360° video streaming** using deep learning.

## Overview
The project aims to reduce bandwidth waste in 360° video streaming by forecasting the viewer’s Field of View (FoV) using:
- Encoder–Decoder **LSTM models** (baseline & dynamic-only)
- **TileChange_8x6** and **EdgeProximity_8x6** event detection
- Classifiers (**Random Forest**, **XGBoost**, **LSTM Classifier**) for predicting tile change risk
- Comprehensive **evaluation of accuracy & overhead**

## Key Directories

| Folder | Description |
|--------|--------------|
| `360FoV_Prediction_GitHub/` | Main project package containing generated setup files, configs, and structure |
| `scripts/` | Training, tuning, and evaluation scripts for LSTM, RF, XGBoost, and classifier models |
| `utils/` | Core utilities for configuration, data loading, metrics computation, and model building |
| *(files in root)* | Include dissertation PDF, requirements, and entry scripts like `main.py` and `user_split.json` |


## Requirements
Create a virtual environment and install dependencies:
```bash
pip install -r requirements.txt
