# 🎥 Field of View (FoV) Prediction for 360° Video Streaming

This repository contains the complete codebase for my MSc thesis project at **University College Cork**, focusing on **predicting user viewports in 360° video streaming** using deep learning.

## 📘 Overview
The project aims to reduce bandwidth waste in 360° video streaming by forecasting the viewer’s Field of View (FoV) using:
- Encoder–Decoder **LSTM models** (baseline & dynamic-only)
- **TileChange_8x6** and **EdgeProximity_8x6** event detection
- Classifiers (**Random Forest**, **XGBoost**, **LSTM Classifier**) for predicting tile change risk
- Comprehensive **evaluation of accuracy & overhead**

## 🧩 Key Directories
| Folder | Description |
|--------|--------------|
| `utils/` | Helper modules for configs, data loading, metrics, and model building |
| `scripts/` | Main training, tuning, and evaluation scripts |
| `docs/` | Thesis literature review and references |
| `data/` | Dataset splits, e.g., `user_split.json` |

## ⚙️ Requirements
Create a virtual environment and install dependencies:
```bash
pip install -r requirements.txt
```

Typical libraries:
```
tensorflow
scikit-learn
xgboost
matplotlib
numpy
pandas
keras-tuner
joblib
```

## 🚀 Usage
1. **Prepare dataset**
   ```bash
   python scripts/add_tile_change.py
   ```
2. **Train FoV LSTM**
   ```bash
   python scripts/train_lstm.py
   ```
3. **Evaluate**
   ```bash
   python scripts/evaluate_model.py
   ```
4. **Dynamic & Edge-Only Training**
   ```bash
   python scripts/train_lstm_dynamic_only.py
   python scripts/evaluation_dynamic.py
   ```
5. **Classifier Training**
   ```bash
   python scripts/train_rf_classifier.py
   python scripts/train_xgb_classifier.py
   python scripts/lstm_classifier.py
   ```

## 📊 Outputs
Each model logs:
- Accuracy, Overhead, and Tile Overlap
- Separate metrics for static & dynamic FoV segments
- Saved models under `saved_models/`
- Visual ROC & PR curves for classifier evaluations

## 📚 Citation
If you use this work, please cite:
> Kashyap, M. (2025). *Field of View Prediction for 360° Video Streaming Using Deep Learning*. MSc Dissertation, University College Cork.
