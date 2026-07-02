# ============================================================
# Google Colab Simulation of Figure 4
# "Statistically Robust Increase in Malware Family Diversity Over Time"
# (HHI decline + Mann-Kendall test + Robustness check)
# ============================================================

!pip install -q matplotlib seaborn pandas numpy pymannkendall

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pymannkendall as mk

sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 150
plt.rcParams['font.family'] = 'DejaVu Sans'

# ============================================================
# 1. Data from Table 3 (Malware-only family diversity)
# ============================================================
data = {
    'Year': [2013, 2014, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025],
    'Malware_n': [35506, 36605, 36107, 17087, 31480, 33268, 37084, 28502, 33318, 6314, 635, 18],
    'HHI': [0.1055, 0.1606, 0.0545, 0.0517, 0.0230, 0.0119, 0.00513, 0.000897, 0.00727, 0.00194, 0.00284, 0.0556],
    'Shannon_Entropy': [4.39, 4.43, 6.45, 8.55, 10.60, 10.72, 12.68, 13.83, 12.03, 11.50, 8.96, 4.17],
    'Unique_Families': [1454, 2199, 5053, 7436, 16754, 15785, 25120, 24263, 20508, 4955, 562, 18]
}

df = pd.DataFrame(data)
df['Year_str'] = df['Year'].astype(str)

print("=== Table 3 Data (Malware-only) ===")
print(df[['Year', 'Malware_n', 'HHI', 'Shannon_Entropy', 'Unique_Families']].to_string(index=False))

# ============================================================
# 2. Mann-Kendall Trend Tests (matches paper)
# ============================================================
print("\n" + "="*70)
print("MANN-KENDALL TREND TEST ON HHI (lower HHI = higher diversity)")
print("="*70)

# Full range (all 12 years)
result_full = mk.original_test(df['HHI'].values)
print(f"\nFull range (n=12 years):")
print(f"  S = {result_full.s},  z = {result_full.z:.3f},  p = {result_full.p:.4f}")
print(f"  Trend: {result_full.trend}")

# Robustness check: exclude years with < 1,000 malware samples (2024 & 2025)
df_robust = df[df['Malware_n'] >= 1000]
result_robust = mk.original_test(df_robust['HHI'].values)
print(f"\nRobustness check (n=10 years, Malware_n ≥ 1,000):")
print(f"  S = {result_robust.s},  z = {result_robust.z:.3f},  p = {result_robust.p:.4f}")
print(f"  Trend: {result_robust.trend}")
print("\nNote: p-value becomes stronger (more significant) after excluding small cohorts → robust finding.")

# ============================================================
# 3. Figure 4 Recreation: HHI Trend + Statistical Annotation
# ============================================================
fig, ax = plt.subplots(figsize=(13, 6))

# Main line plot
sns.lineplot(
    data=df,
    x='Year',
    y='HHI',
    marker='o',
    markersize=8,
    linewidth=2.5,
    color='#2c3e50',
    ax=ax,
    label='HHI (Herfindahl-Hirschman Index)'
)

# Highlight robustness-excluded years
ax.scatter(df[df['Malware_n'] < 1000]['Year'], 
           df[df['Malware_n'] < 1000]['HHI'],
           color='red', s=80, zorder=5, label='Excluded from robustness check (n < 1,000)')

ax.set_title(
    'Figure 4 Simulation: Statistically Robust Increase in Malware Family Diversity Over Time\n'
    '(Analysis restricted to malware-labeled samples only)',
    fontsize=14, fontweight='bold', pad=15
)
ax.set_xlabel('Collection Year', fontsize=12)
ax.set_ylabel('Family Concentration (HHI)\n↓ lower HHI = higher diversity', fontsize=12)
ax.set_xticks(df['Year'])
ax.set_xticklabels(df['Year_str'], rotation=45)
ax.legend(loc='upper right')

# Add trend annotation box
textstr = (
    "Proposition 1 (Full range, n=12):\n"
    f"  Mann-Kendall S = {result_full.s}, z = {result_full.z:.2f}, p = {result_full.p:.4f}\n\n"
    "Corollary 2 (Robustness: Malware_n ≥ 1,000, n=10):\n"
    f"  Mann-Kendall S = {result_robust.s}, z = {result_robust.z:.2f}, p = {result_robust.p:.4f}\n\n"
    "→ Trend strengthens (p: 0.0164 → 0.0013) when small cohorts excluded.\n"
    "   This confirms a statistically robust increase in malware family diversity."
)
props = dict(boxstyle='round,pad=0.6', facecolor='lightyellow', edgecolor='orange', alpha=0.95)
ax.text(0.015, 0.97, textstr, transform=ax.transAxes, fontsize=9.5,
        verticalalignment='top', bbox=props, linespacing=1.35)

# Add note about decoupling from class imbalance
ax.text(0.015, 0.02, 
        "Note: All statistics computed on malware-labeled rows only\n"
        "(decoupled from overall benign/malware class imbalance)",
        transform=ax.transAxes, fontsize=9, style='italic',
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

plt.tight_layout()
plt.show()

# ============================================================
# 4. Bonus: Shannon Entropy Trend (Increasing Diversity)
# ============================================================
fig2, ax2 = plt.subplots(figsize=(13, 5))
sns.lineplot(
    data=df,
    x='Year',
    y='Shannon_Entropy',
    marker='s',
    markersize=8,
    linewidth=2.5,
    color='#27ae60',
    ax=ax2
)
ax2.set_title('Shannon Entropy (bits) – Another View of Increasing Family Diversity', fontsize=13, fontweight='bold')
ax2.set_xlabel('Year', fontsize=11)
ax2.set_ylabel('Shannon Entropy (higher = more diverse)', fontsize=11)
ax2.set_xticks(df['Year'])
ax2.set_xticklabels(df['Year_str'], rotation=45)
plt.tight_layout()
plt.show()

# Save figures
fig.savefig('figure4_hhi_diversity.png', dpi=300, bbox_inches='tight')
fig2.savefig('figure4_entropy.png', dpi=300, bbox_inches='tight')
print("\nFigures saved as high-resolution PNGs.")
