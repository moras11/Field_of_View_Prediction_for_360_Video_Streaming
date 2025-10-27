import os
import numpy as np

def get_config():
    # Sampling rate and window durations
    sampling_rate = 120  # Hz (data recording frequency)
    history_duration_sec = 0.83  # history window (~0.83s, ~100 samples at 120Hz)
    future_duration_sec = 0.25   # future horizon (~0.25s, ~30 samples at 120Hz)

    # Compute sequence lengths from durations
    history_window = int(sampling_rate * history_duration_sec)
    future_window = int(sampling_rate * future_duration_sec)

    return {
        "sampling_rate": sampling_rate,
        "history_duration_sec": history_duration_sec,
        "future_duration_sec": future_duration_sec,
        "history_window": history_window,
        "future_window": future_window,
        "batch_size": 64,
        "n_layers": 2,
        "n_units": 128,
        "epochs": 8,
        "patience": 5,
        "fov_h_deg": 110,       # horizontal FoV angle in degrees
        "fov_v_deg": 90,        # vertical FoV angle in degrees
        "equi_width": 1024,     # equirectangular video width (pixels)
        "equi_height": 512,     # equirectangular video height (pixels)
        "tiling": [ (4, 4), (8, 6), (10, 8) ],  # list of tiling configurations to evaluate
        "tile_change_column": "tileChange_8x6",
        "model_dir": "saved_models",
        "model_name": "baseline_weighted_8x6.h5",  # Or any name you like
        "dataset_path": "Dataset",
        #"data_path": "/content/drive/MyDrive/FoV_Project/File For Google Colab/Dataset",   # path to dataset root (should contain 'Logs' subfolder)
        "data_path": "/content/drive/MyDrive/FoV_Project/File For Google Colab/Dataset_TileChange_8x6",

        "log_dir": "Logs",
        "log_name": "training_log.csv",
        "result_dir": "results",
        "user_split_file": "/content/drive/MyDrive/FoV_Project/File For Google Colab/user_split.json",
        "use_head_pos": True,      # whether to include head position (x,y,z) in input features
        "train_users": ["user1", "user2"],
        "test_users": ["user3"],

    }
