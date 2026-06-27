"""
plot_tradeoff.py — MAAA trade-off visualisation (Figure 5 in the paper).

Plots across four datasets:
  1. lambda vs cross-modal divergence.
  2. lambda vs post-attack accuracy.
  3. lambda vs attack efficiency: (1 - accuracy) / divergence.
  4. Combined dual-axis plot (accuracy + divergence) per dataset.
"""

import matplotlib.pyplot as plt
import numpy as np
import os


# ============================================================
# Experimental results aggregated from eval runs (eps=0.3).
# ============================================================
# 4 datasets x 5 lambda values: 0 = standard PGD, 0.5/1.0/2.0/5.0 = MAAA.
lambdas = [0.0, 0.5, 1.0, 2.0, 5.0]

# Clean accuracy (reference only; not plotted).
clean_acc = {
    "ciciot2022":    0.9731,
    "cipherspectrum":0.9578,
    "cstnet-tls1.3": 0.8568,
    "iscxvpn":       0.9420,
}

# Post-attack accuracy under PGD / MAAA.
attacked_acc = {
    "ciciot2022":    [0.6801, 0.8194, 0.8271, 0.8338, 0.8405],
    "cipherspectrum":[0.5804, 0.6488, 0.6560, 0.6677, 0.6728],
    "cstnet-tls1.3": [0.6477, 0.7407, 0.7606, 0.7730, 0.7857],
    "iscxvpn":       [0.5059, 0.6699, 0.7004, 0.7269, 0.7662],
}

# Cross-modal divergence under PGD / MAAA.
divergence = {
    "ciciot2022":    [0.0388, 0.0497, 0.0474, 0.0442, 0.0454],
    "cipherspectrum":[0.0331, 0.0411, 0.0389, 0.0361, 0.0347],
    "cstnet-tls1.3": [0.0856, 0.0742, 0.0664, 0.0631, 0.0599],
    "iscxvpn":       [0.0534, 0.0583, 0.0523, 0.0446, 0.0375],
}

# Per-dataset visual style.
styles = {
    "ciciot2022":    {"color": "#1f77b4", "marker": "o", "label": "CICIoT2022"},
    "cipherspectrum":{"color": "#ff7f0e", "marker": "s", "label": "CipherSpectrum"},
    "cstnet-tls1.3": {"color": "#2ca02c", "marker": "^", "label": "CSTNet-TLS1.3"},
    "iscxvpn":       {"color": "#d62728", "marker": "D", "label": "ISCXVPN"},
}

# Output directory.
save_dir = "/home/ygz/NetMambaPlus/output/figures"
os.makedirs(save_dir, exist_ok=True)


# ============================================================
# --- Figure 1: lambda vs divergence ---
# ============================================================
plt.figure(figsize=(7, 5))
for ds in attacked_acc.keys():
    plt.plot(lambdas, divergence[ds],
             color=styles[ds]["color"],
             marker=styles[ds]["marker"],
             label=styles[ds]["label"],
             linewidth=2, markersize=8)

plt.xlabel(r"$\lambda$ (Modal-Awareness Weight)", fontsize=12)
plt.ylabel("Cross-Modal Divergence", fontsize=12)
plt.title("Impact of Modal-Awareness on Divergence (ε=0.3)", fontsize=13)
plt.legend(fontsize=11, loc='best')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(save_dir, "fig1_lambda_vs_divergence.png"), dpi=200)
plt.close()
print("Saved: fig1_lambda_vs_divergence.png")


# ============================================================
# --- Figure 2: lambda vs post-attack accuracy ---
# ============================================================
plt.figure(figsize=(7, 5))
for ds in attacked_acc.keys():
    plt.plot(lambdas, attacked_acc[ds],
             color=styles[ds]["color"],
             marker=styles[ds]["marker"],
             label=styles[ds]["label"],
             linewidth=2, markersize=8)

plt.xlabel(r"$\lambda$ (Modal-Awareness Weight)", fontsize=12)
plt.ylabel("Accuracy under Attack", fontsize=12)
plt.title("Impact of Modal-Awareness on Attack Strength (ε=0.3)", fontsize=13)
plt.legend(fontsize=11, loc='best')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(save_dir, "fig2_lambda_vs_accuracy.png"), dpi=200)
plt.close()
print("Saved: fig2_lambda_vs_accuracy.png")


# ============================================================
# --- Figure 3: attack efficiency vs lambda ---
# efficiency = (1 - post-attack accuracy) / divergence
# Higher efficiency means more classification error per unit of divergence cost.
# ============================================================
plt.figure(figsize=(7, 5))
for ds in attacked_acc.keys():
    eff = [(1.0 - acc) / div for acc, div in zip(attacked_acc[ds], divergence[ds])]
    plt.plot(lambdas, eff,
             color=styles[ds]["color"],
             marker=styles[ds]["marker"],
             label=styles[ds]["label"],
             linewidth=2, markersize=8)

plt.xlabel(r"$\lambda$ (Modal-Awareness Weight)", fontsize=12)
plt.ylabel(r"Attack Efficiency: $\frac{1 - \mathrm{Acc}}{\mathrm{Divergence}}$", fontsize=12)
plt.title("Trade-off: Attack Strength vs Stealthiness (ε=0.3)", fontsize=13)
plt.legend(fontsize=11, loc='best')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(save_dir, "fig3_attack_efficiency.png"), dpi=200)
plt.close()
print("Saved: fig3_attack_efficiency.png")


# ============================================================
# --- Figure 4: combined dual-axis plot (accuracy + divergence) per dataset ---
# ============================================================
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
axes = axes.flatten()

for idx, ds in enumerate(attacked_acc.keys()):
    ax1 = axes[idx]
    ax2 = ax1.twinx()

    # left y-axis: divergence
    line1 = ax1.plot(lambdas, divergence[ds],
                     'o-', color='#1f77b4', linewidth=2, markersize=8,
                     label='Divergence')
    ax1.set_xlabel(r"$\lambda$", fontsize=11)
    ax1.set_ylabel("Cross-Modal Divergence", color='#1f77b4', fontsize=11)
    ax1.tick_params(axis='y', labelcolor='#1f77b4')

    # right y-axis: post-attack accuracy
    line2 = ax2.plot(lambdas, attacked_acc[ds],
                     's--', color='#d62728', linewidth=2, markersize=8,
                     label='Acc under Attack')
    ax2.set_ylabel("Accuracy under Attack", color='#d62728', fontsize=11)
    ax2.tick_params(axis='y', labelcolor='#d62728')

    ax1.set_title(styles[ds]["label"], fontsize=13)
    ax1.grid(True, alpha=0.3)

    # merged legend
    lines = line1 + line2
    labels_legend = [l.get_label() for l in lines]
    ax1.legend(lines, labels_legend, loc='best', fontsize=10)

plt.suptitle("Trade-off across Datasets (ε=0.3)", fontsize=14, y=1.00)
plt.tight_layout()
plt.savefig(os.path.join(save_dir, "fig4_combined_tradeoff.png"), dpi=200)
plt.close()
print("Saved: fig4_combined_tradeoff.png")


# ============================================================
# --- print quantitative summary ---
# ============================================================
print("\n========== Quantitative summary ==========")
print(f"{'Dataset':<18} {'Best λ':>8} {'Max div gain':>14} {'Acc cost':>12}")
print("-" * 60)

for ds in attacked_acc.keys():
    base_div = divergence[ds][0]
    base_acc = attacked_acc[ds][0]
    div_gains = [(d - base_div) / base_div * 100 for d in divergence[ds][1:]]
    best_idx = np.argmax(div_gains)
    best_lambda = lambdas[1:][best_idx]
    best_gain = div_gains[best_idx]
    acc_cost = attacked_acc[ds][1:][best_idx] - base_acc
    print(f"{styles[ds]['label']:<18} {best_lambda:>8.1f} "
          f"{best_gain:>+13.2f}% {acc_cost:>+15.4f}")

print("All figures saved to: " + save_dir)