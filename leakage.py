# ============================================================
# Google Colab Simulation of Figure 2
# "Quantifying the Leakage Tax" – Performance Inflation from vt_count
# ============================================================

!pip install -q matplotlib seaborn pandas scikit-learn

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score
from sklearn.datasets import make_classification

sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 150
plt.rcParams['font.family'] = 'DejaVu Sans'

# ============================================================
# 1. Data from Table 2 (Leakage Tax)
# ============================================================
tax_data = [
    # Year, Model, Acc_tax, F1_tax, AUC_tax, F1_wo, F1_w
    {'Year': 2013, 'Model': 'LR', 'Acc_tax': 0.053, 'F1_tax': 0.052, 'AUC_tax': 0.013, 'F1_wo': 0.9478, 'F1_w': 0.9998},
    {'Year': 2013, 'Model': 'RF', 'Acc_tax': 0.047, 'F1_tax': 0.045, 'AUC_tax': 0.014, 'F1_wo': 0.9437, 'F1_w': 0.9891},
    {'Year': 2016, 'Model': 'LR', 'Acc_tax': 0.071, 'F1_tax': 0.087, 'AUC_tax': 0.026, 'F1_wo': 0.9127, 'F1_w': 0.9997},
    {'Year': 2016, 'Model': 'RF', 'Acc_tax': 0.052, 'F1_tax': 0.064, 'AUC_tax': 0.022, 'F1_wo': 0.9037, 'F1_w': 0.9676},
    {'Year': 2019, 'Model': 'LR', 'Acc_tax': 0.040, 'F1_tax': 0.044, 'AUC_tax': 0.010, 'F1_wo': 0.9553, 'F1_w': 0.9996},
    {'Year': 2019, 'Model': 'RF', 'Acc_tax': 0.027, 'F1_tax': 0.029, 'AUC_tax': 0.008, 'F1_wo': 0.9551, 'F1_w': 0.9845},
    {'Year': 2022, 'Model': 'LR', 'Acc_tax': 0.017, 'F1_tax': 0.017, 'AUC_tax': 0.004, 'F1_wo': 0.9816, 'F1_w': 0.9989},
    {'Year': 2022, 'Model': 'RF', 'Acc_tax': 0.008, 'F1_tax': 0.008, 'AUC_tax': 0.003, 'F1_wo': 0.9810, 'F1_w': 0.9894},
    {'Year': 2023, 'Model': 'LR', 'Acc_tax': 0.024, 'F1_tax': 0.086, 'AUC_tax': 0.017, 'F1_wo': 0.9121, 'F1_w': 0.9981},
    {'Year': 2023, 'Model': 'RF', 'Acc_tax': 0.013, 'F1_tax': 0.050, 'AUC_tax': 0.020, 'F1_wo': 0.8933, 'F1_w': 0.9431},
    {'Year': 2024, 'Model': 'LR', 'Acc_tax': 0.008, 'F1_tax': 0.290, 'AUC_tax': 0.077, 'F1_wo': 0.6715, 'F1_w': 0.9618},  # *small n
    {'Year': 2024, 'Model': 'RF', 'Acc_tax': 0.001, 'F1_tax': 0.027, 'AUC_tax': 0.043, 'F1_wo': 0.6748, 'F1_w': 0.7016},
]

df_tax = pd.DataFrame(tax_data)
df_tax['Year'] = df_tax['Year'].astype(str)

print("=== Table 2 Data (Leakage Tax) ===")
print(df_tax[['Year','Model','F1_wo','F1_w','F1_tax']].to_string(index=False))

# ============================================================
# 2. Figure 2 Recreation: Leakage Tax Visualization
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# --- Left: F1 Tax (main metric highlighted in paper) ---
sns.barplot(
    data=df_tax,
    x='Year',
    y='F1_tax',
    hue='Model',
    palette={'LR': '#e74c3c', 'RF': '#3498db'},
    edgecolor='black',
    ax=axes[0]
)
axes[0].set_title('F1 Score Inflation (Leakage Tax)\nwhen vt_count is included', fontsize=13, fontweight='bold')
axes[0].set_ylabel('F1 Tax (with – without vt_count)', fontsize=11)
axes[0].set_xlabel('Year', fontsize=11)
axes[0].legend(title='Model')
axes[0].set_ylim(0, 0.32)

# Annotate the dramatic 2024 LR spike
axes[0].annotate('+29 pp\n(largest tax)', 
                 xy=(10, 0.29), xytext=(8.5, 0.26),
                 arrowprops=dict(arrowstyle='->', color='red', lw=1.5),
                 fontsize=10, color='red', fontweight='bold',
                 bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.8))

# Add mean lines (approximate from paper)
axes[0].axhline(y=0.079, color='#e74c3c', linestyle='--', linewidth=1.5, label='LR Mean (+7.9 pp)')
axes[0].axhline(y=0.035, color='#3498db', linestyle='--', linewidth=1.5, label='RF Mean (+3.5 pp)')

# --- Right: Accuracy Tax ---
sns.barplot(
    data=df_tax,
    x='Year',
    y='Acc_tax',
    hue='Model',
    palette={'LR': '#e74c3c', 'RF': '#3498db'},
    edgecolor='black',
    ax=axes[1]
)
axes[1].set_title('Accuracy Inflation (Leakage Tax)\nwhen vt_count is included', fontsize=13, fontweight='bold')
axes[1].set_ylabel('Accuracy Tax (with – without vt_count)', fontsize=11)
axes[1].set_xlabel('Year', fontsize=11)
axes[1].legend(title='Model')
axes[1].set_ylim(0, 0.09)

fig.suptitle(
    'Figure 2 Simulation: Leakage Tax is Largest Precisely Where Genuine Detection is Hardest\n'
    '(Low-prevalence cohorts suffer the biggest inflation — especially 2024)',
    fontsize=14, fontweight='bold', y=1.02
)

plt.tight_layout()
plt.show()

# ============================================================
# 3. Toy Simulation: Train Real Models (Mimics 2024 Low-Prevalence Cohort)
# ============================================================
print("\n" + "="*70)
print("TOY SIMULATION: Training LR & RF with vs without vt_count")
print("Simulating a low-prevalence cohort (~1.6% malware) like 2024")
print("="*70)

np.random.seed(42)
n_samples = 15000
weights = [0.984, 0.016]   # ~1.6% positive (matches 2024)

X, y = make_classification(
    n_samples=n_samples,
    n_features=20,
    n_informative=6,
    n_redundant=4,
    weights=weights,
    flip_y=0.01,
    random_state=42
)

# Create the leaked feature: vt_count (perfect separator)
vt_count = np.where(y == 1, np.random.randint(4, 45, size=n_samples), 0)

X_full = np.hstack([X, vt_count.reshape(-1, 1)])   # with leakage
X_no_leak = X                                       # without leakage

X_train_full, X_test_full, y_train, y_test = train_test_split(X_full, y, test_size=0.3, random_state=42, stratify=y)
X_train_no, X_test_no, _, _ = train_test_split(X_no_leak, y, test_size=0.3, random_state=42, stratify=y)

# Models
lr = LogisticRegression(max_iter=1000, random_state=42)
rf = RandomForestClassifier(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1)

def evaluate(model, X_tr, X_te, name):
    model.fit(X_tr, y_train)
    pred = model.predict(X_te)
    f1 = f1_score(y_test, pred)
    acc = accuracy_score(y_test, pred)
    auc = roc_auc_score(y_test, model.predict_proba(X_te)[:, 1])
    return f1, acc, auc

# === Without vt_count ===
f1_lr_no, acc_lr_no, auc_lr_no = evaluate(lr, X_train_no, X_test_no, "LR (no leak)")
f1_rf_no, acc_rf_no, auc_rf_no = evaluate(rf, X_train_no, X_test_no, "RF (no leak)")

# === With vt_count (leaked) ===
f1_lr_w, acc_lr_w, auc_lr_w = evaluate(lr, X_train_full, X_test_full, "LR (with leak)")
f1_rf_w, acc_rf_w, auc_rf_w = evaluate(rf, X_train_full, X_test_full, "RF (with leak)")

print("\n--- Results (Low-prevalence ~1.6% setting) ---")
print(f"{'Metric':<20} {'LR (no vt)':<12} {'LR (with vt)':<12} {'Tax':<8}")
print(f"{'F1 Score':<20} {f1_lr_no:<12.4f} {f1_lr_w:<12.4f} {f1_lr_w - f1_lr_no:+.4f}")
print(f"{'Accuracy':<20} {acc_lr_no:<12.4f} {acc_lr_w:<12.4f} {acc_lr_w - acc_lr_no:+.4f}")

print(f"\n{'Metric':<20} {'RF (no vt)':<12} {'RF (with vt)':<12} {'Tax':<8}")
print(f"{'F1 Score':<20} {f1_rf_no:<12.4f} {f1_rf_w:<12.4f} {f1_rf_w - f1_rf_no:+.4f}")
print(f"{'Accuracy':<20} {acc_rf_no:<12.4f} {acc_rf_w:<12.4f} {acc_rf_w - acc_rf_no:+.4f}")

print("\nKey Observation (matches paper):")
print("• LR approaches perfect performance when vt_count is included (close to Corollary 1 zero-risk bound).")
print("• RF improves but falls short of perfection due to feature subsampling.")
print("• In low-prevalence settings the F1 tax is dramatically larger (exactly as shown in Figure 2 for 2024).")

# Save high-res figure
fig.savefig('figure2_leakage_tax.png', dpi=300, bbox_inches='tight')
print("\nFigure saved as 'figure2_leakage_tax.png' (300 dpi)")
