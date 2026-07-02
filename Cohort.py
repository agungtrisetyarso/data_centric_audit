# ============================================================
# Google Colab Simulation of Figure 1
# "Malware Prevalence per Annual Cohort in the LAMDA Benchmark"
# + Leakage Demonstration
# ============================================================

# --- 1. Install & Import Libraries ---
!pip install -q matplotlib seaborn pandas scikit-learn

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_auc_score, confusion_matrix

sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 150
plt.rcParams['font.family'] = 'DejaVu Sans'

# --- 2. Data from Table 1 (Train splits, var_thresh_0.0001) ---
data = {
    'Year': [2013, 2014, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025],
    'Total_Rows': [69144, 80946, 87354, 79315, 83433, 72840, 81658, 64924, 69132, 43483, 38741, 35730],
    'Malware': [35506, 36605, 36107, 17087, 31480, 33268, 37084, 28502, 33318, 6314, 635, 18],
    'Benign': [33638, 44341, 51247, 62228, 51953, 39572, 44574, 36422, 35814, 37169, 38106, 35712],
    'Malware_Pct': [51.3, 45.2, 41.3, 21.5, 37.7, 45.7, 45.4, 43.9, 48.2, 14.5, 1.6, 0.05]
}

df = pd.DataFrame(data)
df['Year_str'] = df['Year'].astype(str)   # treat as categorical for proper spacing

print("=== Table 1 Data (Malware Prevalence) ===")
print(df[['Year', 'Total_Rows', 'Malware', 'Benign', 'Malware_Pct']].to_string(index=False))

# --- 3. Main Figure: Malware Prevalence Bar Chart ---
fig, ax = plt.subplots(figsize=(13, 6))

bars = sns.barplot(
    data=df,
    x='Year_str',
    y='Malware_Pct',
    palette='viridis',
    edgecolor='black',
    linewidth=0.8,
    ax=ax
)

# Add value labels on top of bars
for bar, pct in zip(bars.patches, df['Malware_Pct']):
    height = bar.get_height()
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        height + 1.8,
        f'{pct:.1f}%',
        ha='center',
        va='bottom',
        fontsize=10,
        fontweight='bold',
        color='black'
    )

ax.set_title(
    'Malware Prevalence per Annual Cohort in the LAMDA Benchmark\n'
    '(Train splits • var_thresh_0.0001 configuration)',
    fontsize=14, fontweight='bold', pad=15
)
ax.set_xlabel('Collection Year', fontsize=12)
ax.set_ylabel('Malware Prevalence (%)', fontsize=12)
ax.set_ylim(0, 65)
ax.tick_params(axis='x', rotation=45)

# Add annotation box (key finding from the paper)
textstr = (
    "Key Audit Finding (Lemma 1 & Corollary 1):\n"
    "• vt_count → label match rate = 100.0%\n"
    "• Single-feature ROC-AUC = 1.0 (zero exceptions)\n"
    "  across all 48 publicly released splits.\n\n"
    "Any classifier that includes vt_count as a feature\n"
    "trivially achieves perfect accuracy without learning\n"
    "any semantic malware-detection signal."
)
props = dict(boxstyle='round,pad=0.5', facecolor='lightyellow', edgecolor='orange', alpha=0.95)
ax.text(0.015, 0.97, textstr, transform=ax.transAxes, fontsize=9.5,
        verticalalignment='top', bbox=props, linespacing=1.35)

plt.tight_layout()
plt.show()

# --- 4. Optional: Stacked Count View (Malware vs Benign) ---
fig2, ax2 = plt.subplots(figsize=(13, 5))

ax2.bar(df['Year_str'], df['Malware'], label='Malware (label=1)', color='#e74c3c', edgecolor='black')
ax2.bar(df['Year_str'], df['Benign'], bottom=df['Malware'], label='Benign (label=0)', color='#3498db', edgecolor='black')

ax2.set_title('Absolute Sample Counts per Cohort (Stacked)', fontsize=13, fontweight='bold')
ax2.set_xlabel('Year', fontsize=11)
ax2.set_ylabel('Number of Samples', fontsize=11)
ax2.legend(loc='upper right')
ax2.tick_params(axis='x', rotation=45)

for i, row in df.iterrows():
    total = row['Total_Rows']
    ax2.text(i, total + 1500, f'{total:,}', ha='center', fontsize=8, color='gray')

plt.tight_layout()
plt.show()

# --- 5. Leakage Simulation (Demonstrates Lemma 1) ---
print("\n=== Leakage Simulation (Why AUC = 1.0) ===")
print("We simulate one cohort with the exact rule from the paper:\n"
      "label = 1  if and only if  vt_count > 0")

np.random.seed(42)
n_samples = 5000
vt_count = np.concatenate([
    np.zeros(2500, dtype=int),                    # benign samples
    np.random.randint(4, 60, size=2500)           # malware samples (min vt_count=4)
])
true_label = (vt_count > 0).astype(int)

# Perfect separation
auc = roc_auc_score(true_label, vt_count)
cm = confusion_matrix(true_label, (vt_count > 0).astype(int))

print(f"\nSimulated single-feature ROC-AUC = {auc:.4f}")
print("Confusion Matrix (vt_count > 0 predicts label):")
print(cm)
print("\n→ This matches exactly what the authors observed across all 48 real LAMDA splits.")

# --- 6. Save figures (optional) ---
fig.savefig('figure1_prevalence.png', dpi=300, bbox_inches='tight')
fig2.savefig('figure1_counts_stacked.png', dpi=300, bbox_inches='tight')
print("\nFigures saved as PNG (high resolution for papers).")
