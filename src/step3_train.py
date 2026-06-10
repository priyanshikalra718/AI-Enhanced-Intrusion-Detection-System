# ============================================================
# STEP 3: Model Training
# ============================================================

import numpy as np
from sklearn.ensemble import RandomForestClassifier
import joblib
import os
import time

# ── Path Setup ────────────────────────────────────────────────
BASE_DIR  = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
MODEL_DIR = os.path.join(BASE_DIR, 'models')

print("=" * 60)
print("STEP 3: Training the Model...")
print("=" * 60)

# ── Check Files Exist ─────────────────────────────────────────
required = ['X_train.npy', 'y_train.npy']
for f in required:
    path = os.path.join(MODEL_DIR, f)
    if not os.path.exists(path):
        print(f"❌ ERROR: {f} not found.")
        print("   Please run step2_preprocessing.py first.")
        exit()

# ── Load Preprocessed Data ────────────────────────────────────
print("\nLoading preprocessed data...")
X_train = np.load(os.path.join(MODEL_DIR, 'X_train.npy'))
y_train = np.load(os.path.join(MODEL_DIR, 'y_train.npy'))
print(f"   X_train shape : {X_train.shape}")
print(f"   y_train shape : {y_train.shape}")
print(f"   Classes found : {len(np.unique(y_train))}")

# ── Train Model ───────────────────────────────────────────────
print("\nInitializing Random Forest Classifier...")
print("   n_estimators = 100 trees")
print("   max_depth    = 20")
print("   n_jobs       = -1 (all CPU cores)")
print("\nTraining... (this may take 2–5 minutes)\n")

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=20,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1,
    verbose=1
)

start   = time.time()
model.fit(X_train, y_train)
elapsed = time.time() - start

print(f"\n✅ Training complete in {elapsed:.1f} seconds!")

# ── Save Model ────────────────────────────────────────────────
model_path = os.path.join(MODEL_DIR, 'ids_model.pkl')
joblib.dump(model, model_path)
print(f"✅ Model saved → models/ids_model.pkl")

# ── Train Accuracy ────────────────────────────────────────────
train_score = model.score(X_train, y_train)
print(f"\nTraining Accuracy: {train_score * 100:.2f}%")

# ── Feature Importance ────────────────────────────────────────
print("\nTop 15 Most Important Features:")
print("-" * 55)
feature_names = joblib.load(os.path.join(MODEL_DIR, 'feature_names.pkl'))
importances   = model.feature_importances_
indices       = np.argsort(importances)[::-1][:15]

for rank, idx in enumerate(indices, 1):
    bar = "█" * int(importances[idx] * 200)
    print(f"   {rank:2}. {feature_names[idx]:<38} {importances[idx]:.4f}  {bar}")

print("\n" + "=" * 60)
print("✅ STEP 3 COMPLETE!")
print("   Next → Run: python src/step4_evaluate.py")
print("=" * 60)