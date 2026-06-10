# ============================================================
# STEP 1: Data Loading & Exploratory Data Analysis (EDA)
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ── Path Setup ────────────────────────────────────────────────
BASE_DIR  = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DATA_DIR  = os.path.join(BASE_DIR, 'data')
DATA_PATH = os.path.join(DATA_DIR, 'CICIDS2017.csv')

print("=" * 60)
print("STEP 1: Loading Dataset...")
print("=" * 60)

# ── Load Dataset ──────────────────────────────────────────────
if not os.path.exists(DATA_PATH):
    print(f"\n❌ ERROR: Dataset not found at {DATA_PATH}")
    print("   Please download CICIDS2017.csv from Kaggle and")
    print("   place it inside the 'data/' folder.")
    exit()

df = pd.read_csv(DATA_PATH)
df.columns = df.columns.str.strip()  # Remove leading/trailing spaces

print(f"\n✅ Dataset Loaded Successfully!")
print(f"   Rows    : {df.shape[0]:,}")
print(f"   Columns : {df.shape[1]}")

# ── Data Types ────────────────────────────────────────────────
print("\n" + "=" * 60)
print("Data Types Summary:")
print("=" * 60)
print(df.dtypes.value_counts())

# ── Label Distribution ────────────────────────────────────────
print("\n" + "=" * 60)
print("Label Distribution (Attack Types):")
print("=" * 60)
label_counts = df['Label'].value_counts()
print(label_counts)
print(f"\nTotal unique labels: {df['Label'].nunique()}")

# ── Missing Values ────────────────────────────────────────────
print("\n" + "=" * 60)
print("Missing Values Per Column:")
print("=" * 60)
missing = df.isnull().sum()
missing_cols = missing[missing > 0]
if len(missing_cols) > 0:
    print(missing_cols)
else:
    print("✅ No missing values found!")

# ── Infinite Values ───────────────────────────────────────────
numeric_df = df.select_dtypes(include=[np.number])
inf_count  = np.isinf(numeric_df).sum().sum()
print(f"\n⚠️  Total Infinite values found: {inf_count}")

# ── Basic Stats ───────────────────────────────────────────────
print("\n" + "=" * 60)
print("Basic Statistics (first 5 numeric columns):")
print("=" * 60)
print(df.describe().iloc[:, :5].to_string())

# ── Plot 1: Label Distribution ────────────────────────────────
print("\nGenerating Label Distribution plot...")
plt.figure(figsize=(14, 7))
colors = sns.color_palette("viridis", len(label_counts))
sns.barplot(x=label_counts.values, y=label_counts.index, palette=colors)
plt.title('Network Traffic Label Distribution\n(Normal vs Attack Types)', fontsize=16)
plt.xlabel('Number of Samples', fontsize=12)
plt.ylabel('Traffic Label', fontsize=12)
for i, v in enumerate(label_counts.values):
    plt.text(v + 100, i, f'{v:,}', va='center', fontsize=9)
plt.tight_layout()
save_path = os.path.join(DATA_DIR, 'label_distribution.png')
plt.savefig(save_path, dpi=150)
plt.show()
print(f"✅ Saved → {save_path}")

# ── Plot 2: Null Heatmap ──────────────────────────────────────
print("\nGenerating Missing Values heatmap...")
plt.figure(figsize=(14, 4))
sns.heatmap(df.isnull().T, cbar=False, cmap='Reds')
plt.title('Missing Values Heatmap', fontsize=14)
plt.tight_layout()
save_path2 = os.path.join(DATA_DIR, 'missing_values.png')
plt.savefig(save_path2, dpi=150)
plt.show()
print(f"✅ Saved → {save_path2}")

# ── Plot 3: Correlation of first 10 features ─────────────────
print("\nGenerating Correlation heatmap (top 10 numeric columns)...")
plt.figure(figsize=(12, 8))
top_cols = numeric_df.columns[:10]
corr = numeric_df[top_cols].corr()
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', linewidths=0.5)
plt.title('Feature Correlation Heatmap (Top 10 Features)', fontsize=14)
plt.tight_layout()
save_path3 = os.path.join(DATA_DIR, 'correlation_heatmap.png')
plt.savefig(save_path3, dpi=150)
plt.show()
print(f"✅ Saved → {save_path3}")

print("\n" + "=" * 60)
print("✅ STEP 1 COMPLETE!")
print("   Next → Run: python src/step2_preprocessing.py")
print("=" * 60)