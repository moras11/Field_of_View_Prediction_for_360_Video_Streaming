# file: scripts/lstm_classifier.py
import os, sys, json, time, numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

# ── Make project root importable ──────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# ── Quiet TF logs (optional) ──────────────────────────────────────────────────
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")

# ── Import config + data loader (support both top-level and utils.*) ─────────
try:
    from utils.config import get_config
    from utils.data_loader import create_dataset
except ModuleNotFoundError:
    from config import get_config
    from data_loader import create_dataset

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    precision_recall_curve, roc_curve, auc
)
from collections import Counter

# ── Helpers ──────────────────────────────────────────────────────────────────
def ensure_dirs(cfg):
    os.makedirs(cfg['model_dir'], exist_ok=True)
    os.makedirs(cfg['result_dir'], exist_ok=True)

def human_bytes(n):
    for u in ["B","KB","MB","GB","TB"]:
        if n < 1024: return f"{n:.1f}{u}"
        n /= 1024
    return f"{n:.1f}PB"

def model_param_size_bytes(model):
    params = np.sum([np.prod(v.shape) for v in model.trainable_weights])
    return int(params * 4)  # fp32

def save_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)

def plot_curves(y_true, y_prob, out_prefix):
    # ROC
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    plt.figure()
    plt.plot(fpr, tpr)
    plt.plot([0,1],[0,1], linestyle="--")
    plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title(f"ROC (AUC={roc_auc:.3f})")
    plt.grid(True); plt.tight_layout()
    plt.savefig(out_prefix + "_roc.png", dpi=180); plt.close()

    # PR
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = auc(rec, prec)
    plt.figure()
    plt.plot(rec, prec)
    plt.xlabel("Recall"); plt.ylabel("Precision")
    plt.title(f"Precision-Recall (AUC={pr_auc:.3f})")
    plt.grid(True); plt.tight_layout()
    plt.savefig(out_prefix + "_pr.png", dpi=180); plt.close()
    return roc_auc, pr_auc

# ── Label construction: Critical if (tileChange OR edgeProx) in next k steps ─
def make_labels_from_crosses(train_crosses, test_crosses, edge_prox_train=None, edge_prox_test=None, k=1):
    """
    train_crosses/test_crosses shape typically: (N, future_window, 4 or 1)
      - If 4: TL/BR horizontal/vertical crossings; >0 means tile edge crossed
      - If 1: already a binary tileChange flag per future step (0/1)
    edge_prox_* shape: (N, future_window, 1) with 0/1 (optional). If None, treat as zeros.
    Label per sample: 1 if ANY event in first k future steps, else 0.
    """
    def to_change_flag(c):
        c = np.asarray(c)
        if c.ndim == 3 and c.shape[-1] > 1:
            # any crossing at a step -> 1
            return (np.sum(np.abs(c), axis=2) > 0).astype(np.int32)
        elif c.ndim == 3 and c.shape[-1] == 1:
            return (c[...,0] > 0).astype(np.int32)
        else:
            raise ValueError("crosses tensor unexpected shape:", c.shape)

    ch_tr = to_change_flag(train_crosses)
    ch_te = to_change_flag(test_crosses)
    if edge_prox_train is None: edge_prox_train = np.zeros((ch_tr.shape[0], ch_tr.shape[1], 1), dtype=np.int32)
    if edge_prox_test  is None: edge_prox_test  = np.zeros((ch_te.shape[0], ch_te.shape[1], 1), dtype=np.int32)
    ep_tr = (edge_prox_train[...,0] > 0).astype(np.int32)
    ep_te = (edge_prox_test[...,0]  > 0).astype(np.int32)

    def window_any(a, b, kk):
        y = []
        T = a.shape[1]
        kk = min(max(int(kk), 1), T)
        for i in range(a.shape[0]):
            y.append(1 if (a[i,:kk].max() or b[i,:kk].max()) else 0)
        return np.array(y, dtype=np.int32)

    y_tr = window_any(ch_tr, ep_tr, k)
    y_te = window_any(ch_te, ep_te, k)
    return y_tr, y_te

# ── Build the LSTM classifier ────────────────────────────────────────────────
def build_lstm_classifier(history, n_units=128, n_layers=1, dropout=0.2, feat_dim=3):
    inp = layers.Input(shape=(history, feat_dim))
    x = inp
    for _ in range(max(n_layers-1, 0)):
        x = layers.LSTM(n_units, return_sequences=True)(x)
        x = layers.Dropout(dropout)(x)
    x = layers.LSTM(n_units)(x)
    x = layers.Dropout(dropout)(x)
    out = layers.Dense(1, activation='sigmoid')(x)
    model = models.Model(inp, out)
    model.compile(optimizer='adam',
                  loss='binary_crossentropy',
                  metrics=['accuracy',
                           tf.keras.metrics.Precision(name='precision'),
                           tf.keras.metrics.Recall(name='recall'),
                           tf.keras.metrics.AUC(name='roc_auc')])
    return model

# ── Threshold tuning: pick tau that maximizes F1 on validation (held-out) ───
def best_threshold_f1(y_true, y_prob):
    from sklearn.metrics import f1_score
    taus = np.linspace(0.05, 0.95, 19)
    best_tau, best_f1 = 0.5, -1
    for t in taus:
        f1 = f1_score(y_true, (y_prob>=t).astype(int))
        if f1 > best_f1:
            best_f1, best_tau = f1, t
    return best_tau, best_f1

def main():
    cfg = get_config()
    ensure_dirs(cfg)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_prefix = os.path.join(cfg['result_dir'], f"lstm_classifier_{stamp}")

    # 1) Load sequences (same as your LSTM predictor dataset)
    data = create_dataset(cfg)
    # try to unpack crosses if present
    if len(data) == 6:
        X_train, Y_train, X_test, Y_test, train_crosses, test_crosses = data
    elif len(data) == 5:
        X_train, Y_train, X_test, Y_test, train_crosses = data
        test_crosses = np.zeros((X_test.shape[0], cfg['future_window'], 1), dtype=np.int32)
    else:
        X_train, Y_train, X_test, Y_test = data
        # fallback: no crosses available -> cannot label properly
        raise RuntimeError("create_dataset did not return crosses; please enable crosses in loader.")

    history = X_train.shape[1]
    feat_dim = X_train.shape[2]

    # 2) Build labels: Critical vs Safe (k=1 step lookahead; adjust if you want)
    # edgeProx arrays are optional; pass None for now (tileChange only). Plug your real tensors later.
    y_train = None; y_test = None
    y_train, y_test = make_labels_from_crosses(train_crosses, test_crosses,
                                               edge_prox_train=None, edge_prox_test=None,
                                               k=1)
    # Class balance info
    ctrain = Counter(y_train.tolist()); ctest = Counter(y_test.tolist())
    print("Train label counts:", ctrain, " Test label counts:", ctest)

    # 3) Train/val split from train set (small holdout)
    n = X_train.shape[0]
    val_frac = 0.1
    n_val = int(n*val_frac)
    X_tr, X_val = X_train[:-n_val], X_train[-n_val:]
    y_tr, y_val = y_train[:-n_val], y_train[-n_val:]

    # 4) Optional: class weights for imbalance
    total = len(y_tr)
    w0 = total / (2.0 * (y_tr==0).sum())
    w1 = total / (2.0 * (y_tr==1).sum())
    class_weight = {0: w0, 1: w1}
    print("Class weights:", class_weight)

    # 5) Build model
    n_units = cfg.get('n_units', 128)
    n_layers = cfg.get('n_layers', 1)
    drop     = cfg.get('dropout', 0.2)
    model = build_lstm_classifier(history, n_units, n_layers, drop, feat_dim)
    model.summary()

    # 6) Train with timing + callbacks
    ckpt_path = os.path.join(cfg['model_dir'], "lstm_classifier_best.keras")
    callbacks = [
        EarlyStopping(patience=cfg.get('patience', 8), restore_best_weights=True),
        ModelCheckpoint(ckpt_path, save_best_only=True)
    ]
    t0 = time.perf_counter()
    hist = model.fit(X_tr, y_tr,
                     validation_data=(X_val, y_val),
                     epochs=cfg.get('epochs', 50),
                     batch_size=cfg.get('batch_size', 128),
                     class_weight=class_weight,
                     callbacks=callbacks,
                     verbose=1)
    train_time = time.perf_counter() - t0
    # Save final model too
    final_path = os.path.join(cfg['model_dir'], "lstm_classifier_final.keras")
    model.save(final_path)

    # 7) Size metrics
    ram_bytes = model_param_size_bytes(model)
    disk_size = os.path.getsize(final_path)
    print(f"Params RAM (fp32): {human_bytes(ram_bytes)} | File size: {human_bytes(disk_size)}")

    # 8) Evaluate on test
    # Timing
    def eval_once():
        return model.evaluate(X_test, y_test, verbose=0)
    t_eval0 = time.perf_counter(); ev = eval_once(); t_eval = time.perf_counter()-t_eval0
    print("Test eval:", ev, f" in {t_eval:.3f}s")

    # Probability outputs + threshold tuning on validation set
    yprob_val = model.predict(X_val, verbose=0).ravel()
    tau, best_f1 = best_threshold_f1(y_val, yprob_val)
    print(f"Chosen threshold τ={tau:.2f} (val F1={best_f1:.3f})")

    # Final test metrics at τ
    yprob = model.predict(X_test, verbose=0).ravel()
    ypred = (yprob >= tau).astype(np.int32)
    report = classification_report(y_test, ypred, target_names=['Safe','Critical'], output_dict=True)
    cm = confusion_matrix(y_test, ypred)
    roc_auc = roc_auc_score(y_test, yprob)
    pr_auc = auc(*precision_recall_curve(y_test, yprob)[1::-1])  # (rec,prec) -> auc

    print(json.dumps(report, indent=2))
    print("Confusion matrix:\n", cm)
    print(f"ROC-AUC: {roc_auc:.4f}  PR-AUC: {pr_auc:.4f}")

    # 9) Save everything
    out = {
        "train_time_sec": train_time,
        "eval_time_sec": t_eval,
        "model_file": final_path,
        "param_ram_bytes": ram_bytes,
        "param_ram_human": human_bytes(ram_bytes),
        "file_size_bytes": disk_size,
        "file_size_human": human_bytes(disk_size),
        "threshold": float(tau),
        "roc_auc": float(roc_auc),
        "report": report,
        "confusion_matrix": cm.tolist(),
        "config_history": int(history),
        "config_feat_dim": int(feat_dim),
        "class_weights": {str(k): float(v) for k,v in class_weight.items()}
    }
    save_json(out_prefix + "_metrics.json", out)
    with open(out_prefix + "_cls_report.txt", "w") as f:
        f.write(classification_report(y_test, ypred, target_names=['Safe','Critical']))
        f.write("\nConfusion matrix:\n" + np.array2string(cm))

    roc_auc2, pr_auc2 = plot_curves(y_test, yprob, out_prefix)
    # Redundant but handy
    print(f"Saved metrics → {out_prefix}_metrics.json")
    print(f"Saved report  → {out_prefix}_cls_report.txt")
    print(f"Saved plots   → {out_prefix}_roc.png, {out_prefix}_pr.png")

if __name__ == "__main__":
    main()
