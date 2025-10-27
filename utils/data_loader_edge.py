import os
import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

def create_dataset(config):
    base_dir = os.path.join(config["data_path"], "Logs")
    history = config["history_window"]
    future = config["future_window"]

    # Load user split
    split_file = config.get("user_split_file", "user_split.json")
    try:
        with open(split_file, "r") as f:
            split = json.load(f)
        train_users = split["train_users"]
        test_users = split["test_users"]
    except FileNotFoundError:
        raise FileNotFoundError(f"[ERROR] User split file not found: {split_file}")

    def process_users(user_list):
        X_data, Y_data, cross_data = [], [], []
        for user in user_list:
            user_dir = os.path.join(base_dir, user)
            if not os.path.isdir(user_dir):
                print(f"[Warning] User folder missing: {user_dir}")
                continue

            for filename in os.listdir(user_dir):
                if not filename.endswith(".csv"):
                    continue
                file_path = os.path.join(user_dir, filename)

                try:
                    df = pd.read_csv(file_path)
                except Exception as e:
                    print(f"[Error] Failed to read {file_path}: {e}")
                    continue

                # ✅ Filter for edgeProximity_8x6 == 1
                if "edgeProximity_8x6" not in df.columns:
                    print(f"[Skipping] No edgeProximity_8x6 column in {file_path}")
                    continue

                df = df[df["edgeProximity_8x6"] == 1]

                # === Select feature and target columns ===
                feature_cols = []
                if config.get("use_head_pos", False):
                    feature_cols += ["head_x", "head_y", "head_z"]
                feature_cols += ["head_yaw", "head_pitch", "head_roll", "eye_x_t", "eye_y_t", "eye_z_t"]
                target_cols = ["eye_x_t", "eye_y_t", "eye_z_t"]

                # === Select tileChange column ===
                tile_change_col = None
                forced_tile_col = config.get("tile_change_column", None)

                if forced_tile_col and forced_tile_col in df.columns:
                    tile_change_col = forced_tile_col
                else:
                    for candidate in ["tileChange_4x4", "tileChange_8x6", "tileChange_10x8"]:
                        if candidate in df.columns:
                            tile_change_col = candidate
                            break

                if not tile_change_col:
                    print(f"[Skipping] No tileChange_* column found in {file_path}")
                    continue

                base_cross_cols = ["tl_h_cross", "tl_v_cross", "br_h_cross", "br_v_cross"]
                cross_cols = [col for col in base_cross_cols if col in df.columns]
                if tile_change_col:
                    cross_cols.append(tile_change_col)
                    print(f"  Using tile change column: {tile_change_col}")

                required_cols = feature_cols + target_cols + cross_cols
                if not all(col in df.columns for col in required_cols):
                    print(f"[Skipping] Missing required columns in {file_path}")
                    continue

                df = df.dropna(subset=required_cols)

                seq_len = len(df)
                if seq_len < history + future:
                    print(f"Skipping {user}/{filename} — only {seq_len} rows (need >= {history+future})")
                    continue

                feat_array = df[feature_cols].values
                target_array = df[target_cols].values
                cross_array = df[cross_cols].values

                for t in range(history, seq_len - future):
                    X_data.append(feat_array[t - history:t])
                    Y_data.append(target_array[t:t + future])
                    cross_data.append(cross_array[t:t + future])

        X_data = np.array(X_data, dtype=np.float32)
        Y_data = np.array(Y_data, dtype=np.float32)
        cross_data = np.array(cross_data, dtype=np.float32) if len(cross_data) > 0 else np.zeros((0, future, 0), dtype=np.float32)
        return X_data, Y_data, cross_data

    print(f"\nTraining on users: {split.get('train_users', [])}")
    X_train, Y_train, train_crosses = process_users(train_users)
    print(f"Testing on users: {split.get('test_users', [])}")
    X_test, Y_test, test_crosses = process_users(test_users)

    if X_train.size == 0 or Y_train.size == 0:
        raise ValueError("[ERROR] No training data found. Check dataset path and user_split configuration.")
    if X_test.size == 0 or Y_test.size == 0:
        print("[Warning] No testing data found (test set may be empty).")

    print(f"\nFinal X_train shape: {X_train.shape}")
    print(f"Final Y_train shape: {Y_train.shape}")
    print(f"Final X_test shape: {X_test.shape}")
    print(f"Final Y_test shape: {Y_test.shape}")
    print(f"Final test_crosses shape: {test_crosses.shape}")

    # Normalize input features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train.reshape(-1, X_train.shape[-1])).reshape(X_train.shape).astype(np.float32)
    if X_test.size != 0:
        X_test = scaler.transform(X_test.reshape(-1, X_test.shape[-1])).reshape(X_test.shape).astype(np.float32)

    return X_train, Y_train, X_test, Y_test, train_crosses, test_crosses
