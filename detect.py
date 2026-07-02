# ============================================================
# Google Colab Simulation of Figure 5
# Generative Model of Detection-Maturation Bias (Theorem 2)
# ============================================================

!pip install -q matplotlib seaborn pandas numpy

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 150
plt.rcParams['font.family'] = 'DejaVu Sans'

np.random.seed(42)

# ============================================================
# 1. Data from Table 1 (Observed Malware Prevalence)
# ============================================================
observed_data = {
    'Year': [2013, 2014, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025],
    'Observed_Prev': [51.3, 45.2, 41.3, 21.5, 37.7, 45.7, 45.4, 43.9, 48.2, 14.5, 1.6, 0.05]
}

df = pd.DataFrame(observed_data)

print("=== Observed Malware Prevalence (from Table 1) ===")
print(df.to_string(index=False))

# ============================================================
# 2. Generative Maturation Model (Theorem 2)
# ============================================================
# T_snap ≈ early/mid 2025 (consistent with 2025 covering only January)
T_snap = 2025.0

# Elapsed maturation time
df['Delta'] = T_snap - df['Year']

# Simple non-decreasing maturation curve τ(Δ)
# τ(Δ) = 1 - exp(-Δ / scale)   → saturates at 1 for large Δ
scale = 3.5   # controls how fast maturation occurs (tunable)

df['tau'] = 1 - np.exp(-df['Delta'] / scale)

# Assume approximately stationary true base rate μ_y for well-covered years (2018–2022)
mu_stationary = df[(df['Year'] >= 2018) & (df['Year'] <= 2022)]['Observed_Prev'].mean() / 100
print(f"\nAssumed stationary true malware base rate μ ≈ {mu_stationary:.3f} (from mature cohorts)")

# Predicted observed prevalence under the model
df['Predicted_Prev'] = mu_stationary * 100 * df['tau']

print("\n=== Model Predictions ===")
print(df[['Year', 'Delta', 'tau', 'Observed_Prev', 'Predicted_Prev']].round(2).to_string(index=False))

# ============================================================
# 3. Figure 5 Recreation: Observed vs Predicted under Maturation Model
# ============================================================
fig, ax = plt.subplots(figsize=(13, 7))

# Observed prevalence (solid)
sns.lineplot(
    data=df,
    x='Year',
    y='Observed_Prev',
    marker='o',
    markersize=9,
    linewidth=2.8,
    color='#e74c3c',
    label='Observed Prevalence (solid line)',
    ax=ax
)

# Predicted under generative model (dashed)
sns.lineplot(
    data=df,
    x='Year',
    y='Predicted_Prev',
    marker='s',
    markersize=7,
    linewidth=2.5,
    linestyle='--',
    color='#3498db',
    label='Predicted under Maturation Model (dashed)',
    ax=ax
)

# Highlight 2024 level shift
ax.axvline(x=2024, color='purple', linestyle=':', linewidth=2, alpha=0.7)
ax.annotate('2024 Level Shift\n(full 12-month coverage\nbut low maturation time)',
            xy=(2024, 1.6), xytext=(2021.5, 25),
            arrowprops=dict(arrowstyle='->', color='purple', lw=1.8),
            fontsize=10, color='purple', fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='lavender', alpha=0.9))

ax.set_title(
    'Figure 5 Simulation: Generative Model of Detection-Maturation Bias (Theorem 2)\n'
    'Explaining the 2024 Level Shift via Insufficient Maturation Time',
    fontsize=14, fontweight='bold', pad=15
)
ax.set_xlabel('Collection Year (y)', fontsize=12)
ax.set_ylabel('Malware Prevalence (%)  π_y', fontsize=12)
ax.set_xticks(df['Year'])
ax.set_xticklabels(df['Year'], rotation=45)
ax.legend(loc='upper right', fontsize=10)
ax.set_ylim(0, 60)

# Equation and explanation box
textstr = (
    "Theorem 2 – Generative Model:\n\n"
    "π_y ≈ μ_y · τ(Δ_y)\n"
    "Δ_y = T_snap − y     (elapsed maturation time)\n\n"
    "τ(Δ) = 1 − exp(−Δ / scale)     (non-decreasing maturation curve)\n"
    "τ(0) = 0,   τ(∞) → 1\n\n"
    "Key Insight:\n"
    "Even if the true base rate μ_y is stationary,\n"
    "cohorts closer to the snapshot freeze date (T_snap)\n"
    "have smaller Δ_y → lower τ(Δ_y) → depressed observed prevalence π_y.\n"
    "This explains the discrete drop in 2024 (full coverage but short maturation)."
)
props = dict(boxstyle='round,pad=0.6', facecolor='lightyellow', edgecolor='orange', alpha=0.95)
ax.text(0.015, 0.97, textstr, transform=ax.transAxes, fontsize=9.2,
        verticalalignment='top', bbox=props, linespacing=1.35)

plt.tight_layout()
plt.show()

# ============================================================
# 4. Interactive Parameter Exploration (optional)
# ============================================================
print("\n" + "="*70)
print("You can re-run the cell after changing 'scale' above to see how")
print("the maturation speed affects the predicted curve for recent years.")
print("="*70)

# Save figure
fig.savefig('figure5_maturation_model.png', dpi=300, bbox_inches='tight')
print("\nHigh-resolution figure saved as 'figure5_maturation_model.png'")
