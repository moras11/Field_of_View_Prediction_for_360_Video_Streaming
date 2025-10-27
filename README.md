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
| `utils/` | Helper modules for configs, data loading, metrics, and model building |
| `scripts/` | Main training, tuning, and evaluation scripts |
| `docs/` | Thesis literature review and references |
| `data/` | Dataset splits, e.g., `user_split.json` |

## Requirements
Create a virtual environment and install dependencies:
```bash
pip install -r requirements.txt
