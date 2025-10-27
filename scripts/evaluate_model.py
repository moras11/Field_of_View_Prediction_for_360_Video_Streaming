
import sys
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model

# Ensure parent directory is on the Python path
script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(script_dir, '..'))
sys.path.append(parent_dir)

from utils import config
from utils import data_loader
from utils import metrics

# Define quartiles locally
accuracy_quartiles = [0.25, 0.5, 0.75]
overhead_quartiles = [0.25, 0.5, 0.75]

# Load configuration and dataset
cfg = config.get_config()
X_train, Y_train, X_test, Y_test, train_crosses, test_crosses = data_loader.create_dataset(cfg)

if X_test.size == 0 or Y_test.size == 0:
    raise ValueError("No test data available for evaluation.")

# Load trained model
model_path = os.path.join(cfg["model_dir"], cfg["model_name"])
if not os.path.isfile(model_path):
    raise FileNotFoundError(f"Trained model not found at {model_path}. Please train the model before evaluating.")

model = tf.keras.models.load_model(model_path, compile=False)
print(f"\n Loaded trained model from: {model_path}")

# Predict on the test set
pred_y = model.predict(X_test)  # shape: (num_samples, future_window, 3)
actual_y = Y_test               # shape: (num_samples, future_window, 3)

# Convert FoV field of view angles to radians
fov_h_rad = cfg["fov_h_deg"] * np.pi / 180.0
fov_v_rad = cfg["fov_v_deg"] * np.pi / 180.0

# Evaluate tile overlap and overhead across different tiling resolutions
print("\n Evaluation Results:")
for (tiles_h, tiles_v) in cfg["tiling"]:
    # Get tile IDs for predicted and actual sequences
    pred_tiles = metrics.get_records_tiles(pred_y, tiles_h, tiles_v,
                                           cfg["equi_width"], cfg["equi_height"],
                                           fov_h_rad, fov_v_rad)
    actual_tiles = metrics.get_records_tiles(actual_y, tiles_h, tiles_v,
                                             cfg["equi_width"], cfg["equi_height"],
                                             fov_h_rad, fov_v_rad)

    # Evaluate accuracy and overhead
    overhead, accuracy = metrics.calculate_metrics(actual_tiles, pred_tiles)
    avg_acc = np.average(accuracy)
    avg_oh = np.average(overhead)
    acc_quartiles = np.quantile(accuracy, accuracy_quartiles)
    oh_quartiles = np.quantile(overhead, overhead_quartiles)

    print(f"\n Tiling {tiles_h}x{tiles_v}")
    print(f"   - Accuracy quartiles: {acc_quartiles} (mean = {avg_acc:.3f})")
    print(f"   - Overhead quartiles: {oh_quartiles} (mean = {avg_oh:.3f})")

    # Evaluate separately for non-static and static FoV segments
    nonstatic_ids, static_ids = metrics.crossings_to_motion_index(test_crosses)

    if nonstatic_ids:
        overhead_ns, acc_ns = metrics.calculate_metrics(
            [actual_tiles[i] for i in nonstatic_ids],
            [pred_tiles[i] for i in nonstatic_ids]
        )
        print(f"   - Non-static samples: Accuracy = {np.average(acc_ns):.3f}, Overhead = {np.average(overhead_ns):.3f}")

    if static_ids:
        overhead_st, acc_st = metrics.calculate_metrics(
            [actual_tiles[i] for i in static_ids],
            [pred_tiles[i] for i in static_ids]
        )
        print(f"   - Static samples: Accuracy = {np.average(acc_st):.3f}, Overhead = {np.average(overhead_st):.3f}")
