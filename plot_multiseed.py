"""
plot_multiseed.py — Multi-seed MAAA result plots (Figures 3 and 4 in the paper).

Figure 1 (ms1): lambda vs cross-modal divergence with error bars.
Figure 2 (ms2): lambda vs post-attack accuracy with error bars.
Figure 3 (ms3): natural divergence vs MAAA divergence gain (scatter + trend line).

Data are the 5-seed mean +/- std produced by multiseed_maaa.py.
"""

import matplotlib.pyplot as plt
import numpy as np
import os

# ============================================================
# Multi-seed results (mean, std) at eps=0.3; lambda in [0(PGD), 0.5, 1.0, 2.0].
# ============================================================
lambdas = [0.0, 0.5, 1.0, 2.0]

# Cross-modal divergence (mean, std).
div_mean = {
    "ciciot2022":    [0.0391, 0.0516, 0.0468, 0.0413],
    "cipherspectrum":[0.0334, 0.0398, 0.0385, 0.0367],
    "cstnet-tls1.3": [0.0857, 0.0742, 0.0679, 0.0638],
    "iscxvpn":       [0.0536, 0.0561, 0.0487, 0.0448],
}
div_std = {
    "ciciot2022":    [0.0005, 0.0025, 0.0024, 0.0021],
    "cipherspectrum":[0.0002, 0.0010, 0.0012, 0.0007],
    "cstnet-tls1.3": [0.0005, 0.0007, 0.0010, 0.0008],
    "iscxvpn":       [0.0009, 0.0021, 0.0019, 0.0025],
}

# Post-attack accuracy (mean, std).
acc_mean = {
    "ciciot2022":    [0.6801, 0.8094, 0.8219, 0.8257],
    "cipherspectrum":[0.5804, 0.6483, 0.6584, 0.6681],
    "cstnet-tls1.3": [0.6477, 0.7403, 0.7600, 0.7736],
    "iscxvpn":       [0.5059, 0.6556, 0.7006, 0.7214],
}
acc_std = {
    "ciciot2022":    [0.0000, 0.0020, 0.0021, 0.0032],
    "cipherspectrum":[0.0000, 0.0018, 0.0010, 0.0017],
    "cstnet-tls1.3": [0.0000, 0.0023, 0.0021, 0.0010],
    "iscxvpn":       [0.0000, 0.0059, 0.0067, 0.0140],
}

styles = {
    "ciciot2022":    {"color": "#1f77b4", "marker": "o", "label": "CICIoT2022"},
    "cipherspectrum":{"color": "#ff7f0e", "marker": "s", "label": "CipherSpectrum"},
    "cstnet-tls1.3": {"color": "#2ca02c", "marker": "^", "label": "CSTNet-TLS1.3"},
    "iscxvpn":       {"color": "#d62728", "marker": "D", "label": "ISCXVPN"},
}

save_dir = "/home/ygz/NetMambaPlus/output/figures"
os.makedirs(save_dir, exist_ok=True)


# ============================================================
# --- Figure 1: lambda vs divergence with error bars ---
# ============================================================
plt.figure(figsize=(7, 5))
for ds in div_mean:
    plt.errorbar(lambdas, div_mean[ds], yerr=div_std[ds],
                 color=styles[ds]["color"], marker=styles[ds]["marker"],
                 label=styles[ds]["label"], linewidth=2, markersize=8,
                 capsize=4, capthick=1.5)
plt.xlabel(r"$\lambda$ (Modal-Awareness Weight)", fontsize=12)
plt.ylabel("Cross-Modal Divergence", fontsize=12)
plt.title("Divergence vs $\\lambda$ with Error Bars (ε=0.3, 5 seeds)", fontsize=13)
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(save_dir, "fig_ms1_divergence_errorbar.png"), dpi=200)
plt.close()
print("Saved: fig_ms1_divergence_errorbar.png")


# ============================================================
# --- Figure 2: lambda vs post-attack accuracy with error bars ---
# ============================================================
plt.figure(figsize=(7, 5))
for ds in acc_mean:
    plt.errorbar(lambdas, acc_mean[ds], yerr=acc_std[ds],
                 color=styles[ds]["color"], marker=styles[ds]["marker"],
                 label=styles[ds]["label"], linewidth=2, markersize=8,
                 capsize=4, capthick=1.5)
plt.xlabel(r"$\lambda$ (Modal-Awareness Weight)", fontsize=12)
plt.ylabel("Accuracy under Attack", fontsize=12)
plt.title("Attack Strength vs $\\lambda$ with Error Bars (ε=0.3, 5 seeds)", fontsize=13)
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(save_dir, "fig_ms2_accuracy_errorbar.png"), dpi=200)
plt.close()
print("Saved: fig_ms2_accuracy_errorbar.png")


# ============================================================
# --- Figure 3: natural divergence vs MAAA gain (scatter with trend line) ---
# x-axis: natural divergence under standard PGD (lambda=0)
# y-axis: divergence gain (%) at lambda=0.5
# ============================================================
plt.figure(figsize=(7, 5))

natural_div = []  # x: natural divergence under PGD
gain_pct = []     # y: divergence gain (%) at lambda=0.5

# per-dataset annotation offsets to avoid overlap
offset_map = {
    "ciciot2022":    (12, -28),  # shift down to avoid title overlap
    "cipherspectrum":(10, 8),
    "cstnet-tls1.3": (-30, 12),  # shift left to avoid right-edge clipping
    "iscxvpn":       (10, 8),
}

for ds in div_mean:
    nd = div_mean[ds][0]   # natural divergence under PGD
    d05 = div_mean[ds][1]  # divergence at lambda=0.5
    gain = (d05 - nd) / nd * 100  # percentage gain
    natural_div.append(nd)
    gain_pct.append(gain)
    # scatter point
    plt.scatter(nd, gain, color=styles[ds]["color"],
                marker=styles[ds]["marker"], s=150, zorder=3,
                label=styles[ds]["label"], edgecolors='black', linewidths=0.8)
    # annotate with dataset name and gain
    plt.annotate(f"{styles[ds]['label']}\n({gain:+.0f}%)",
                 (nd, gain), textcoords="offset points",
                 xytext=offset_map[ds], fontsize=9)

# linear trend line
natural_div = np.array(natural_div)
gain_pct = np.array(gain_pct)
coef = np.polyfit(natural_div, gain_pct, 1)
xline = np.linspace(natural_div.min() * 0.9, natural_div.max() * 1.05, 100)
yline = np.polyval(coef, xline)
plt.plot(xline, yline, '--', color='gray', linewidth=2,
         label=f'Trend (slope={coef[0]:.0f})', zorder=2)

# zero-gain reference line
plt.axhline(y=0, color='red', linestyle=':', linewidth=1, alpha=0.6)

# Pearson correlation
corr = np.corrcoef(natural_div, gain_pct)[0, 1]
plt.text(0.05, 0.05, f"Pearson r = {corr:.3f}",
         transform=plt.gca().transAxes, fontsize=11,
         bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8))

plt.xlabel("Natural Cross-Modal Divergence (under plain PGD)", fontsize=12)
plt.ylabel("MAAA Divergence Gain at λ=0.5 (%)", fontsize=12)
plt.title("Boundary Condition: Natural Divergence vs MAAA Gain", fontsize=13)
plt.legend(fontsize=10, loc='upper right')
plt.grid(True, alpha=0.3)
plt.ylim(-22, 38)
plt.tight_layout()
plt.savefig(os.path.join(save_dir, "fig_ms3_boundary_condition.png"), dpi=200)
plt.close()
print("Saved: fig_ms3_boundary_condition.png")

# --- print trend-line statistics ---
print("\n========== Trend-line analysis ==========")
print(f"Linear fit slope: {coef[0]:.1f}")
print(f"Pearson r: {corr:.4f}")
print("Datasets (natural divergence, gain at lambda=0.5):")
for ds in div_mean:
    nd = div_mean[ds][0]
    gain = (div_mean[ds][1] - nd) / nd * 100
    print(f"  {styles[ds]['label']:<16} ({nd:.4f}, {gain:+.1f}%)")

print(f"All figures saved to: {save_dir}")