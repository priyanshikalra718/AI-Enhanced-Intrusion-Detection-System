# ============================================================
# STEP 4: Model Evaluation
# ============================================================

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)
import joblib
import os

# ── Path Setup ────────────────────────────────────────────────
BASE_DIR  = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
MODEL_DIR = os.path.join(BASE_DIR, 'models')
DATA_DIR  = os.path.join(BASE_DIR, 'data')

print("=" * 60)
print("STEP 4: Evaluating the Model...")
print("=" * 60)

# ── Check Files ───────────────────────────────────────────────
for f in ['ids_model.pkl', 'label_encoder.pkl', 'X_test.npy', 'y_test.npy']:
    if not os.path.exists(os.path.join(MODEL_DIR, f)):
        print(f"❌ ERROR: {f} not found. Run previous steps first.")
        exit()

# ── Load Everything ───────────────────────────────────────────
print("\nLoading model and test data...")
model         = joblib.load(os.path.join(MODEL_DIR, 'ids_model.pkl'))
le            = joblib.load(os.path.join(MODEL_DIR, 'label_encoder.pkl'))
feature_names = joblib.load(os.path.join(MODEL_DIR, 'feature_names.pkl'))
X_test        = np.load(os.path.join(MODEL_DIR, 'X_test.npy'))
y_test        = np.load(os.path.join(MODEL_DIR, 'y_test.npy'))
print(f"   Test samples : {X_test.shape[0]:,}")

# ── Predictions ───────────────────────────────────────────────
print("\nRunning predictions on test set...")
y_pred = model.predict(X_test)

# ── Metrics ───────────────────────────────────────────────────
accuracy  = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
recall    = recall_score(y_test, y_pred, average='weighted', zero_division=0)
f1        = f1_score(y_test, y_pred, average='weighted', zero_division=0)

print("\n" + "=" * 60)
print("📊 MODEL PERFORMANCE RESULTS:")
print("=" * 60)
print(f"   ✅ Accuracy  : {accuracy  * 100:.2f}%")
print(f"   ✅ Precision : {precision * 100:.2f}%")
print(f"   ✅ Recall    : {recall    * 100:.2f}%")
print(f"   ✅ F1 Score  : {f1        * 100:.2f}%")

print("\n" + "-" * 60)
print("Detailed Classification Report:")
print("-" * 60)
print(classification_report(
    y_test, y_pred,
    target_names=le.classes_,
    zero_division=0
))

# ── Plot 1: Confusion Matrix ──────────────────────────────────
print("Generating Confusion Matrix plot...")
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(12, 9))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=le.classes_,
    yticklabels=le.classes_,
    linewidths=0.5
)
plt.title('Confusion Matrix — AI-Enhanced IDS\n', fontsize=16)
plt.ylabel('Actual Label', fontsize=12)
plt.xlabel('Predicted Label', fontsize=12)
plt.xticks(rotation=45, ha='right', fontsize=9)
plt.yticks(rotation=0, fontsize=9)
plt.tight_layout()
cm_path = os.path.join(DATA_DIR, 'confusion_matrix.png')
plt.savefig(cm_path, dpi=150)
plt.show()
print(f"✅ Saved → {cm_path}")

# ── Plot 2: Feature Importance ────────────────────────────────
print("\nGenerating Feature Importance plot...")
importances = model.feature_importances_
indices     = np.argsort(importances)[::-1][:15]
top_features = [feature_names[i] for i in indices]
top_scores   = importances[indices]

plt.figure(figsize=(14, 6))
bars = plt.bar(range(15), top_scores, color=sns.color_palette("viridis", 15))
plt.xticks(range(15), top_features, rotation=45, ha='right', fontsize=9)
plt.title('Top 15 Feature Importances — Random Forest', fontsize=14)
plt.ylabel('Importance Score', fontsize=12)
plt.xlabel('Feature Name', fontsize=12)
for bar, score in zip(bars, top_scores):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.001,
        f'{score:.3f}',
        ha='center', va='bottom', fontsize=8
    )
plt.tight_layout()
fi_path = os.path.join(DATA_DIR, 'feature_importance.png')
plt.savefig(fi_path, dpi=150)
plt.show()
print(f"✅ Saved → {fi_path}")

# ── Plot 3: Metrics Bar Chart ─────────────────────────────────
print("\nGenerating Metrics Summary chart...")
metrics = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
values  = [accuracy, precision, recall, f1]
colors  = ['#2ecc71', '#3498db', '#e67e22', '#9b59b6']

plt.figure(figsize=(8, 5))
bars = plt.bar(metrics, [v * 100 for v in values], color=colors, width=0.5)
plt.ylim(0, 110)
plt.title('Model Performance Metrics', fontsize=14)
plt.ylabel('Score (%)', fontsize=12)
for bar, val in zip(bars, values):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 1,
        f'{val * 100:.2f}%',
        ha='center', va='bottom', fontsize=11, fontweight='bold'
    )
plt.tight_layout()
metrics_path = os.path.join(DATA_DIR, 'metrics_summary.png')
plt.savefig(metrics_path, dpi=150)
plt.show()
print(f"✅ Saved → {metrics_path}")

print("\n" + "=" * 60)
print("✅ STEP 4 COMPLETE!")
print("   Next → Run: streamlit run app/app.py")
print("=" * 60)