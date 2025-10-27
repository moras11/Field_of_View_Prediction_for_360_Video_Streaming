import os
import sys
import tensorflow as tf
from tensorflow.keras import mixed_precision
from tensorflow.keras.callbacks import ModelCheckpoint
import numpy as np

# Enable mixed precision for speedup
mixed_precision.set_global_policy('mixed_float16')

# Allow Colab path resolution
script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(script_dir, '..'))
sys.path.append(parent_dir)

from utils import config
from utils import data_loader
from utils import hyperparameter_tuner

cfg = config.get_config()

print(f"\\nTraining on users: {cfg['train_users']}")
X_train, Y_train, X_test, Y_test, train_crosses, test_crosses = data_loader.create_dataset(cfg)

#Sample weighting logic (for dynamic vs static) ---

tile_change_flags = train_crosses[:, :, -1]
is_dynamic = tile_change_flags.sum(axis=1) > 0
sample_weights = np.where(is_dynamic, 2.0, 1.0)
sample_weights = sample_weights[:, np.newaxis]  # Make it broadcast-safe

print(f"Weighting dynamic samples: {np.sum(is_dynamic)} / {len(is_dynamic)}")



print(f"Final X_train shape: {X_train.shape}")
print(f"Final Y_train shape: {Y_train.shape}")
print(f"Final X_test shape: {X_test.shape}")
print(f"Final Y_test shape: {Y_test.shape}")

# Run tuner to get best model
print("[INFO] Starting hyperparameter tuning...")
model = hyperparameter_tuner.tune_lstm_model(X_train, Y_train, X_test, Y_test, cfg)
print(f"[TUNER] Best model input shape: {model.input_shape}, output shape: {model.output_shape}")

# Save best model during training
checkpoint_cb = ModelCheckpoint(
    filepath="saved_models/best_model.h5",
    save_best_only=True,
    monitor='val_loss',
    verbose=1
)

# Train the model
model.fit(
    X_train, Y_train,
    validation_data=(X_test, Y_test),
    sample_weight=sample_weights,
    epochs=cfg["epochs"],
    batch_size=cfg["batch_size"],
    callbacks=[checkpoint_cb]
)

# Save final model separately
final_model_path = "saved_models/final_model.h5"
model.save(final_model_path)
print(f"\\nTraining completed. Final model saved to: {final_model_path}")

# Save this as the full-dataset version
output_path = "/mnt/data/train_lstm_full.py"
Path(output_path).write_text(train_lstm_full_code)

output_path
