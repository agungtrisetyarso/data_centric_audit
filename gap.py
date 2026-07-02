# ============================================================
# Google Colab Simulation of Figure 3
# "Support Gap in Detection Counts + Threshold Non-Identifiability"
# (Lemma 2 & Theorem 1)
# ============================================================

!pip install -q matplotlib seaborn pandas numpy scikit-learn

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_auc_score

sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 150
plt.rcParams['font.family'] = 'DejaVu Sans'

np.random.seed(42)

# ============================================================
# 1. Synthetic Data Simulation (mimics LAMDA properties)
# ============================================================
# We simulate the exact behavior described in the paper:
# - Benign samples: vt_count = 0
# - Malware samples: vt_count >= 4 (support gap in {1,2,3})

n_benign = 8000
n_malware = 5000

# Benign samples (always vt_count = 0)
vt_benign = np.zeros(n_benign, dtype=int)
label_benign = np.zeros(n_benign, dtype=int)

# Malware samples: minimum vt_count = 4, realistic distribution
vt_malware_low = np.random.randint(4, 12, size=2500)      # many near the threshold
vt_malware_mid  = np.random.randint(10, 30, size=1500)
vt_malware_high = np.random.randint(25, 70, size=1000)    # long tail
vt_malware = np.concatenate([vt_malware_low, vt_malware_mid, vt_malware_high])

label_malware = np.ones(n_malware, dtype=int)

# Combine into DataFrame
df = pd.DataFrame({
    'vt_count': np.concatenate([vt_benign, vt_malware]),
    'label': np.concatenate([label_benign, label_malware])
})

print("=== Simulated Data Summary (mimics LAMDA) ===")
print(f"Total samples: {len(df)}")
print(f"Malware (label=1): {(df['label']==1).sum()} | Benign (label=0): {(df['label']==0).sum()}")
print(f"\nvt_count stats for MALWARE only:")
malware_df = df[df['label']==1]
print(malware_df['vt_count'].describe())
print(f"\nMinimum vt_count among malware: {malware_df['vt_count'].min()}")
print(f"Any malware with vt_count in {{1,2,3}}? {(malware_df['vt_count'].isin([1,2,3])).any()}")

# ============================================================
# 2. Figure 3 Recreation: Support Gap Visualization
# ============================================================
fig, ax = plt.subplots(figsize=(12, 6))

# Histogram of vt_count for malware samples only
sns.histplot(
    data=malware_df,
    x='vt_count',
    bins=range(0, 75, 2),
    color='#e74c3c',
    edgecolor='black',
    alpha=0.85,
    ax=ax,
    label='Malware (label=1)'
)

# Highlight the support gap (1-3)
ax.axvspan(0.5, 3.5, alpha=0.25, color='red', label='Support Gap: No samples in {1,2,3}')
ax.axvline(x=4, color='darkred', linestyle='--', linewidth=2.5, label='Minimum observed vt_count = 4')

ax.set_title(
    'Figure 3 Simulation: Support Gap in Detection Counts Among Malware-Labeled Samples\n'
    '(Lemma 2 & Theorem 1 – Threshold Non-Identifiability)',
    fontsize=14, fontweight='bold', pad=15
)
ax.set_xlabel('vt_count (VirusTotal detection count)', fontsize=12)
ax.set_ylabel('Number of Malware Samples', fontsize=12)
ax.set_xlim(0, 70)
ax.legend(loc='upper right', fontsize=10)

# Annotation box
textstr = (
    "Key Findings from the Audit:\n\n"
    "Lemma 2: For every year, min(vt_count | label=1) = 4\n"
    "         and |{samples with vt_count ∈ {1,2,3} and label=1}| = 0\n\n"
    "Theorem 1: Any threshold τ ∈ {1,2,3,4} produces\n"
    "           exactly the same binary label on the released data.\n"
    "           → The documented 4-engine rule cannot be recovered\n"
    "             from the data alone (non-identifiable)."
)
props = dict(boxstyle='round,pad=0.6', facecolor='lightyellow', edgecolor='orange', alpha=0.95)
ax.text(0.02, 0.97, textstr, transform=ax.transAxes, fontsize=9.5,
        verticalalignment='top', bbox=props, linespacing=1.4)

plt.tight_layout()
plt.show()

# ============================================================
# 3. Demonstration of Theorem 1 (Non-Identifiability)
# ============================================================
print("\n" + "="*75)
print("DEMONSTRATION OF THEOREM 1: Threshold Non-Identifiability")
print("="*75)

def get_label_from_threshold(vt, tau):
    return (vt >= tau).astype(int)

# Check that labels from tau=1,2,3,4 are identical
label_tau1 = get_label_from_threshold(df['vt_count'], 1)
label_tau2 = get_label_from_threshold(df['vt_count'], 2)
label_tau3 = get_label_from_threshold(df['vt_count'], 3)
label_tau4 = get_label_from_threshold(df['vt_count'], 4)

print("\nAre labels from τ=1, 2, 3, 4 all identical?")
print(f"τ=1 vs τ=2 identical? {np.array_equal(label_tau1, label_tau2)}")
print(f"τ=2 vs τ=3 identical? {np.array_equal(label_tau2, label_tau3)}")
print(f"τ=3 vs τ=4 identical? {np.array_equal(label_tau3, label_tau4)}")
print(f"τ=1 vs τ=4 identical? {np.array_equal(label_tau1, label_tau4)}")

# Show single-feature AUC is 1.0 for any of them
print("\nSingle-feature ROC-AUC using vt_count (should be 1.0):")
for tau in [1, 2, 3, 4]:
    pred = get_label_from_threshold(df['vt_count'], tau)
    auc = roc_auc_score(df['label'], pred)
    print(f"  Threshold τ={tau} → AUC = {auc:.4f}")

print("\nConclusion (matches paper):")
print("Because there are ZERO samples with vt_count in {1,2,3}, any threshold")
print("between 1 and 4 produces exactly the same labeling. The true threshold")
print("(documented as 4) cannot be discovered from the released data alone.")

# Save figure
fig.savefig('figure3_support_gap.png', dpi=300, bbox_inches='tight')
print("\nHigh-resolution figure saved as 'figure3_support_gap.png'")
