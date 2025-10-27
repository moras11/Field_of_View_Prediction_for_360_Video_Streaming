import os
import numpy as np
from utils.config import get_config

# Use full dataset loader (not edge-only)
from utils.data_loader import create_dataset

from utils.hyperparameter_tuner_dynamic import tune_lstm_model
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

def main(train_mode="fixed"):
    config = get_config()

    # Load full data (with edgeProximity and tileChange)
    X_train, Y_train, X_test, Y_test, train_crosses, test_crosses = create_dataset(config)

    print(f"Original training shape: {X_train.shape}")

    # === Filtering logic ===
    # Assume last 2 columns of train_crosses are [edgeProximity, tileChange]
    if train_crosses.shape[-1] < 2:
        raise ValueError("Expected at least 2 cross columns: edgeProximity and tileChange")

    edge_idx = -2  # second-last = edgeProximity
    change_idx = -1  # last = tileChange

    edge_flags = train_crosses[:, :, edge_idx]
    change_flags = train_crosses[:, :, change_idx]

    is_edge = edge_flags.sum(axis=1) > 0
    is_dynamic = change_flags.sum(axis=1) > 0

    is_combined = np.logical_or(is_edge, is_dynamic)
    print(f"✅ Using {np.sum(is_combined)} / {len(is_combined)} samples where (dynamic OR edgeProximity)")

    # Filter training data
    X_train = X_train[is_combined]
    Y_train = Y_train[is_combined]
    train_crosses = train_crosses[is_combined]

    # === Optional: test filtering (keep full or do same logic) ===
    X_test_raw, Y_test_raw, crosses_raw = X_test.copy(), Y_test.copy(), test_crosses.copy()

    edge_flags_test = test_crosses[:, :, edge_idx]
    change_flags_test = test_crosses[:, :, change_idx]
    is_combined_test = np.logical_or(edge_flags_test.sum(axis=1) > 0, change_flags_test.sum(axis=1) > 0)

    print(f"Test set: {np.sum(is_combined_test)} / {len(is_combined_test)} are dynamic or edge")
    X_test = X_test[is_combined_test]
    Y_test = Y_test[is_combined_test]
    test_crosses = test_crosses[is_combined_test]

    # === Model config ===
    config["model_name"] = "fov_lstm_model_dynamic_plus_edge.h5"
    model_path = os.path.join(config["model_dir"], config["model_name"])

    model = tune_lstm_model(X_train, Y_train, X_test, Y_test, config)

    os.makedirs(config["model_dir"], exist_ok=True)
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=config["patience"], restore_best_weights=True),
        ModelCheckpoint(model_path, monitor="val_loss", save_best_only=True, verbose=1)
    ]

    model.fit(
        X_train, Y_train,
        validation_data=(X_test, Y_test),
        batch_size=config["batch_size"],
        epochs=config["epochs"],
        callbacks=callbacks,
        verbose=1
    )

    model.save(model_path)
    print(f"✅ Model saved to: {model_path}")

if __name__ == "__main__":
    main()
