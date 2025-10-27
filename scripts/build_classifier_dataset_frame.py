# build_classifier_dataset_frame.py
import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib

DATASET_DIR = "/content/drive/MyDrive/FoV_Project/File For Google Colab/Dataset_TileChange_8x6/Logs"
OUTPUT_FILE = "/content/drive/MyDrive/FoV_Project/File For Google Colab/classifier_datasets/classifier_dataset_frame.npz"
SCALER_FILE = "/content/drive/MyDrive/FoV_Project/File For Google Colab/classifier_datasets/scaler_frame.pkl"

FEATURE_COLS = [
    "head_x", "head_y", "head_z",
    "eye_c_x", "eye_c_y", "eye_c_z",
    "eye_x_t", "eye_y_t", "eye_z_t",
    "head_pitch", "head_yaw", "head_roll"
]
LABEL_COL = "combined_label"  # 1 if (tileChange==1 or edgeProximity==1)

def build_dataset():
    X, Y = [], []
    for user in os.listdir(DATASET_DIR):
        user_path = os.path.join(DATASET_DIR, user)
        if not os.path.isdir(user_path): continue

        for file in os.listdir(user_path):
            if not file.endswith(".csv"): continue
            df = pd.read_csv(os.path.join(user_path, file))

            if "tileChange_8x6" not in df or "edgeProximity_8x6" not in df:
                continue

            df[LABEL_COL] = ((df["tileChange_8x6"] == 1) | (df["edgeProximity_8x6"] == 1)).astype(int)
            X.append(df[FEATURE_COLS].values)
            Y.append(df[LABEL_COL].values)

    X = np.vstack(X)
    Y = np.concatenate(Y)

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    np.savez(OUTPUT_FILE, X=X, Y=Y)
    joblib.dump(scaler, SCALER_FILE)

    print(f"[DONE] Saved {X.shape[0]} samples → {OUTPUT_FILE}")
    print(f" Positives={np.sum(Y)}, Negatives={np.sum(Y==0)}")

if __name__ == "__main__":
    build_dataset()
