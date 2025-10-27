import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    precision_recall_curve, roc_curve, auc
)
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.dummy import DummyClassifier
import matplotlib.pyplot as plt
import pandas as pd
import joblib

# =========================
# CONFIG
# =========================
TRAIN_DATA = "/content/drive/MyDrive/FoV_Project/File For Google Colab/classifier_datasets/classifier_dataset_frame.npz"
MODEL_OUT = "/content/drive/MyDrive/FoV_Project/File For Google Colab/rf_classifier.joblib"

# =========================
# LOAD DATA
# =========================
print(f"[INFO] Loading dataset: {TRAIN_DATA}")
data = np.load(TRAIN_DATA)
X, Y = data["X"], data["Y"]
print(f"[INFO] Dataset shape: X={X.shape}, Y={Y.shape}")
print(f" Positives={np.sum(Y)}, Negatives={len(Y) - np.sum(Y)}")

# =========================
# TRAIN/TEST SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42, stratify=Y
)

# =========================
# TRAIN RF CLASSIFIER
# =========================
print("[INFO] Training RandomForestClassifier...")
clf = RandomForestClassifier(
    n_estimators=200,
    max_depth=25,
    class_weight="balanced",  # ⚡ handles imbalance
    n_jobs=-1,
    random_state=42
)
clf.fit(X_train, y_train)

# =========================
# EVALUATION
# =========================
print("[INFO] Evaluating model...")
y_pred = clf.predict(X_test)
y_proba = clf.predict_proba(X_test)[:, 1]

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc = roc_auc_score(y_test, y_proba)

print(f"\n🔎 Evaluation Metrics:")
print(f" Accuracy : {acc:.4f}")
print(f" Precision: {prec:.4f}")
print(f" Recall   : {rec:.4f}")
print(f" F1 Score : {f1:.4f}")
print(f" ROC-AUC  : {roc:.4f}")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nDetailed Classification Report:")
print(classification_report(y_test, y_pred, digits=4))

# =========================
# SANITY CHECKS
# =========================
print("\n[CHECK 1] Cross-Validation")
scores = cross_val_score(clf, X, Y, cv=5, scoring="accuracy")
print(" CV Accuracies:", scores, "Mean:", scores.mean())

print("\n[CHECK 2] Random Label Test")
clf_shuffled = RandomForestClassifier(
    n_estimators=200, max_depth=25, class_weight="balanced", n_jobs=-1, random_state=42
)
clf_shuffled.fit(X_train, np.random.permutation(y_train))
print(" Accuracy with random labels:", clf_shuffled.score(X_test, y_test))

print("\n[CHECK 3] Dummy Baseline")
dummy = DummyClassifier(strategy="most_frequent")
dummy.fit(X_train, y_train)
print(" Dummy baseline accuracy:", dummy.score(X_test, y_test))

print("\n[CHECK 4] ROC & Precision-Recall Curves")
# ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_proba)
roc_auc = auc(fpr, tpr)
plt.plot(fpr, tpr, label=f'ROC curve (area = {roc_auc:.2f})')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.show()

# Precision-Recall Curve
precision, recall, _ = precision_recall_curve(y_test, y_proba)
plt.plot(recall, precision, label="PR curve")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.legend()
plt.show()

print("\n[CHECK 5] Feature Importances")
feat_names = [f"f{i}" for i in range(X.shape[1])]  # since dataset is np.array
importances = clf.feature_importances_
feat_df = pd.DataFrame({"Feature": feat_names, "Importance": importances})
print(feat_df.sort_values("Importance", ascending=False).head(15))

# =========================
# SAVE MODEL
# =========================
joblib.dump(clf, MODEL_OUT)
print(f"[SAVED] Model saved to {MODEL_OUT}")
