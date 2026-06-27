"""Plot accuracy vs perturbation budget (epsilon) — Figure 2 in the paper."""
import matplotlib.pyplot as plt
import os

# Accuracy under PGD at increasing epsilon budgets (CICIoT2022, fgt_base backbone).
epsilons = [0.03, 0.06, 0.1, 0.2, 0.3, 0.5, 0.8, 1.0]
accuracy = [0.9712, 0.9625, 0.9404, 0.8300, 0.6801, 0.4505, 0.3381, 0.3151]

plt.figure(figsize=(7, 5))
plt.plot(epsilons, accuracy, color="#1f77b4", marker="o",
         linewidth=2, markersize=8)
plt.axhline(y=1/6, color='gray', linestyle=':', linewidth=1.2, alpha=0.7,
            label='Random guess (6 classes)')  # CICIoT2022 has 6 classes; chance = 1/6
plt.xlabel(r"Perturbation Budget $\epsilon$", fontsize=12)
plt.ylabel("Accuracy under Attack", fontsize=12)
plt.title("Robustness Curve under Increasing Perturbation\n(CICIoT2022, fgt_base)", fontsize=13)
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.tight_layout()

save_dir = "/home/ygz/NetMambaPlus/output/figures"
os.makedirs(save_dir, exist_ok=True)
plt.savefig(os.path.join(save_dir, "fig_epsilon_curve.png"), dpi=200)
plt.close()
print(f"Figure saved: {save_dir}/fig_epsilon_curve.png")