# ============================================================
# STEP 2: Data Preprocessing
# ============================================================

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import joblib
import os

# ── Path Setup ────────────────────────────────────────────────
BASE_DIR  = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DATA_PATH = os.path.join(BASE_DIR, 'data', 'CICIDS2017.csv')
MODEL_DIR = os.path.join(BASE_DIR, 'models')
os.makedirs(MODEL_DIR, exist_ok=True)

print("=" * 60)
print("STEP 2: Preprocessing Data...")
print("=" * 60)

# ── Load Dataset ──────────────────────────────────────────────
if not os.path.exists(DATA_PATH):
    print(f"❌ ERROR: Dataset not found at {DATA_PATH}")
    exit()

print("\nLoading dataset...")
df = pd.read_csv(DATA_PATH)
df.columns = df.columns.str.strip()
print(f"✅ Loaded: {df.shape[0]:,} rows × {df.shape[1]} columns")

# ── Remove Infinite Values ────────────────────────────────────
print("\n[1/5] Removing infinite values...")
df.replace([np.inf, -np.inf], np.nan, inplace=True)
print(f"   Done.")

# ── Remove Null Values ────────────────────────────────────────
print("\n[2/5] Removing null values...")
before = len(df)
df.dropna(inplace=True)
after  = len(df)
print(f"   Removed : {before - after:,} rows")
print(f"   Remaining: {after:,} rows")

# ── Remove Duplicate Rows ─────────────────────────────────────
print("\n[3/5] Removing duplicate rows...")
before = len(df)
df.drop_duplicates(inplace=True)
after  = len(df)
print(f"   Removed : {before - after:,} duplicate rows")
print(f"   Remaining: {after:,} rows")

# ── Encode Labels ─────────────────────────────────────────────
print("\n[4/5] Encoding labels...")
le = LabelEncoder()
df['Label'] = le.fit_transform(df['Label'])
joblib.dump(le, os.path.join(MODEL_DIR, 'label_encoder.pkl'))

print("   Label classes found:")
for i, cls in enumerate(le.classes_):
    count = (df['Label'] == i).sum()
    print(f"     {i:2} → {cls:<35} ({count:,} samples)")

# ── Features & Target Split ───────────────────────────────────
print("\n[5/5] Splitting features and target...")
X = df.drop('Label', axis=1)
y = df['Label']

# Keep only numeric columns
X = X.select_dtypes(include=[np.number])
print(f"   Feature columns : {X.shape[1]}")
print(f"   Target classes  : {y.nunique()}")

# Save feature names
feature_names = list(X.columns)
joblib.dump(feature_names, os.path.join(MODEL_DIR, 'feature_names.pkl'))
print(f"   ✅ Feature names saved")

# ── Train / Test Split ────────────────────────────────────────
print("\nSplitting into train/test (80% / 20%)...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
print(f"   Train samples : {X_train.shape[0]:,}")
print(f"   Test  samples : {X_test.shape[0]:,}")

# ── Feature Scaling ───────────────────────────────────────────
print("\nScaling features with StandardScaler...")
scaler         = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)
joblib.dump(scaler, os.path.join(MODEL_DIR, 'scaler.pkl'))
print("   ✅ Scaler saved → models/scaler.pkl")

# ── Save Numpy Arrays ─────────────────────────────────────────
print("\nSaving processed arrays...")
np.save(os.path.join(MODEL_DIR, 'X_train.npy'), X_train_scaled)
np.save(os.path.join(MODEL_DIR, 'X_test.npy'),  X_test_scaled)
np.save(os.path.join(MODEL_DIR, 'y_train.npy'), y_train.values)
np.save(os.path.join(MODEL_DIR, 'y_test.npy'),  y_test.values)
print("   ✅ X_train.npy, X_test.npy, y_train.npy, y_test.npy saved")

print("\n" + "=" * 60)
print("✅ STEP 2 COMPLETE!")
print("   Next → Run: python src/step3_train.py")
print("=" * 60)