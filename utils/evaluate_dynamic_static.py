import numpy as np, os
from tensorflow import keras

import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import os
import sys

# Force Python to recognize the project root
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, ".."))
sys.path.append(project_root)

from utils.data_loader import create_dataset
from utils.metrics import get_records_tiles, calculate_metrics
from utils.config_tileChange_8x6 import get_config



cfg = get_config()

X_train, Y_train, X_test, Y_test, train_crosses, test_crosses = create_dataset(cfg)
model = keras.models.load_model(os.path.join(cfg["model_dir"], cfg["model_name"]), compile=False)

pred_y = model.predict(X_test)
print("test_crosses shape:", test_crosses.shape)
tile_change_seq = test_crosses[:, :, -1]      # tileChange (last column)
edge_flags = test_crosses[:, :, -2]           # edgeProximity (second-last column)

is_dynamic = tile_change_seq.any(axis=1)
is_edge = edge_flags.any(axis=1)

is_combined = np.logical_or(is_dynamic, is_edge)
combined_indices = np.where(is_combined)[0]

only_dynamic = np.where(np.logical_and(is_dynamic, ~is_edge))[0]
only_edge = np.where(np.logical_and(is_edge, ~is_dynamic))[0]
both_dynamic_edge = np.where(np.logical_and(is_dynamic, is_edge))[0]

tiles_h, tiles_v = 8, 6
fov_h_rad, fov_v_rad = np.deg2rad(cfg["fov_h_deg"]), np.deg2rad(cfg["fov_v_deg"])

def evaluate_subset(indices, name):
    pred_tiles = get_records_tiles(pred_y[indices], tiles_h, tiles_v, cfg["equi_width"], cfg["equi_height"], fov_h_rad, fov_v_rad)
    actual_tiles = get_records_tiles(Y_test[indices], tiles_h, tiles_v, cfg["equi_width"], cfg["equi_height"], fov_h_rad, fov_v_rad)
    overhead, accuracy = calculate_metrics(actual_tiles, pred_tiles)
    print(f"{name} frames - Accuracy: {np.mean(accuracy):.4f}, Overhead: {np.mean(overhead):.4f}")

evaluate_subset(combined_indices, "Combined (Dynamic ∪ Edge)")
evaluate_subset(only_dynamic, "Only Dynamic")
evaluate_subset(only_edge, "Only Edge")
evaluate_subset(both_dynamic_edge, "Both Dynamic ∩ Edge")
