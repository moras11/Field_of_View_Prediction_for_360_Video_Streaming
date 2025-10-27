import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
from tensorflow.keras.models import load_model
from utils.config import get_config
from utils.data_loader import create_dataset
from utils.metrics import get_records_tiles, calculate_metrics, crossings_to_motion_index


def main():
    config = get_config()
    config["model_name"] = "fov_lstm_model_dynamic_tuned.h5"

    print(f"\n Loading test data from: {config['data_path']}")
    _, _, X_test, Y_test, _, test_crosses = create_dataset(config)

    print(f" Original test shape: {X_test.shape}")

    # Filter only dynamic test samples
    tile_change_flags = test_crosses[:, :, -1]
    is_dynamic = tile_change_flags.sum(axis=1) > 0
    X_test = X_test[is_dynamic]
    Y_test = Y_test[is_dynamic]
    test_crosses = test_crosses[is_dynamic]

    print(f" Dynamic test shape: {X_test.shape}")

    model_path = os.path.join(config["model_dir"], config["model_name"])
    print(f" Loading model from: {model_path}")
    model = load_model(model_path, compile=False)

    fov_h_rad = config["fov_h_deg"] * np.pi / 180
    fov_v_rad = config["fov_v_deg"] * np.pi / 180

    pred_y = model.predict(X_test, verbose=1)

    for tiles_h, tiles_v in config["tiling"]:
        print(f"\n Evaluating with tiling: {tiles_h}x{tiles_v}")

        pred_tiles = get_records_tiles(pred_y, tiles_h, tiles_v,
                                       config["equi_width"], config["equi_height"], fov_h_rad, fov_v_rad)
        actual_tiles = get_records_tiles(Y_test, tiles_h, tiles_v,
                                         config["equi_width"], config["equi_height"], fov_h_rad, fov_v_rad)

        overhead, accuracy = calculate_metrics(actual_tiles, pred_tiles)
        print(f" Overall Accuracy: {np.mean(accuracy):.4f}")
        print(f" Overall Overhead: {np.mean(overhead):.4f}")

        print(" Segmenting into Static and Non-Static...")
        non_static, static = crossings_to_motion_index(test_crosses)

        if non_static:
            ov_ns, acc_ns = calculate_metrics(
                [actual_tiles[i] for i in non_static],
                [pred_tiles[i] for i in non_static]
            )
            print(f"   Non-Static Accuracy: {np.mean(acc_ns):.4f}, Overhead: {np.mean(ov_ns):.4f}")
        else:
            print("   No non-static samples detected.")

        if static:
            ov_s, acc_s = calculate_metrics(
                [actual_tiles[i] for i in static],
                [pred_tiles[i] for i in static]
            )
            print(f"   Static Accuracy: {np.mean(acc_s):.4f}, Overhead: {np.mean(ov_s):.4f}")
        else:
            print("  ℹ No static samples detected (as expected for dynamic-only test).")

if __name__ == "__main__":
    main()
