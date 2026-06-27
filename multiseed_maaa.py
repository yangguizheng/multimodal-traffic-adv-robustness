"""
multiseed_maaa.py — Multi-seed reproducibility study for the MAAA trade-off.

For each random seed:
  1. Re-initialise and retrain the three CMCD modal heads.
  2. Run MAAA (standard PGD and varying lambda) and record post-attack accuracy
     and cross-modal divergence.
Aggregate mean +/- std over all seeds.

The backbone (NetMamba+) is frozen; the only source of randomness is the
modal-head initialisation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import json
import numpy as np
import random


# ============================================================
# --- reuse modules defined in companion scripts ---
# ============================================================
import sys
sys.path.insert(0, "/home/ygz/NetMambaPlus")
from cross_modal_consistency import ModalClassifier, cross_modal_divergence
from modal_aware_attack import modal_aware_attack, evaluate_clean


def set_seed(seed):
    """Fix all random sources for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ============================================================
# --- train per-modality heads for a given seed ---
# ============================================================
def train_modal_heads(base_model, train_loader, args, device, seed,
                      feat_dim=192, epochs=10):
    """Initialise and train the three modal heads under the given random seed."""
    set_seed(seed)

    byte_clf = ModalClassifier(feat_dim, args.nb_classes).to(device)
    size_clf = ModalClassifier(feat_dim, args.nb_classes).to(device)
    iat_clf  = ModalClassifier(feat_dim, args.nb_classes).to(device)

    optimizer = torch.optim.Adam(
        list(byte_clf.parameters()) +
        list(size_clf.parameters()) +
        list(iat_clf.parameters()), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    base_model.eval()
    for epoch in range(epochs):
        byte_clf.train(); size_clf.train(); iat_clf.train()
        for x_byte, x_size, x_interval, labels in train_loader:
            x_byte = x_byte.to(device); x_size = x_size.to(device)
            x_interval = x_interval.to(device); labels = labels.to(device)

            with torch.no_grad():
                out = base_model(x_byte.float(), x_size, x_interval)

            loss_b = criterion(byte_clf(out["byte_feat"]), labels)
            loss_s = criterion(size_clf(out["size_feat"]), labels)
            loss_i = criterion(iat_clf(out["iat_feat"]),  labels)
            loss = (loss_b + loss_s + loss_i) / 3.0

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    return {"byte": byte_clf, "size": size_clf, "iat": iat_clf}


# ============================================================
# --- evaluate a single (epsilon, lambda) configuration ---
# ============================================================
def run_config(base_model, modal_classifiers, test_loader,
               epsilon, lambda_div, device):
    base_model.eval()
    correct, total = 0, 0
    all_divs = []

    for x_byte, x_size, x_interval, labels in test_loader:
        x_byte = x_byte.to(device); x_size = x_size.to(device)
        x_interval = x_interval.to(device); labels = labels.to(device)

        x_byte_adv = modal_aware_attack(
            base_model, modal_classifiers,
            x_byte, x_size, x_interval, labels,
            epsilon=epsilon, lambda_div=lambda_div, device=device)

        with torch.no_grad():
            out = base_model(x_byte_adv, x_size, x_interval)
            preds = out["logits"].argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            bl = modal_classifiers["byte"](out["byte_feat"])
            sl = modal_classifiers["size"](out["size_feat"])
            il = modal_classifiers["iat"](out["iat_feat"])
            all_divs.extend(cross_modal_divergence(bl, sl, il).cpu().tolist())

    return correct / total, float(np.mean(all_divs))


# ============================================================
# --- entry point ---
# ============================================================
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # --- configuration ---
    DATASET = "iscxvpn"  # set to the target dataset
    ckpt_path = f"/home/ygz/NetMambaPlus/output/{DATASET}/fgt_base/checkpoint-best.pth"
    SEEDS = [0, 1, 2, 3, 4]
    # (label, epsilon, lambda_div) configurations to evaluate
    CONFIGS = [
        ("PGD(eps=0.3)",      0.3, 0.0),
        ("MAAA(eps=0.3,l=0.5)", 0.3, 0.5),
        ("MAAA(eps=0.3,l=1.0)", 0.3, 1.0),
        ("MAAA(eps=0.3,l=2.0)", 0.3, 2.0),
    ]
    # ===================================

    from util.loader_model import get_model_classifier
    from util.loader_data import get_data_loader

    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    args = checkpoint["args"]
    args.device = device; args.num_workers = 4; args.pin_mem = True

    base_model = get_model_classifier(args)
    base_model.load_state_dict(checkpoint["model"], strict=False)
    base_model = base_model.to(device).eval()
    for p in base_model.parameters():
        p.requires_grad = False
        print(f"[{DATASET}] backbone loaded")

    train_loader, _ = get_data_loader(
        args, data_path=os.path.join(args.data_path, "data-train.json"),
        data_ratio=1.0, random_sampler=True)
    test_loader, _ = get_data_loader(
        args, data_path=os.path.join(args.data_path, "data-test.json"),
        data_ratio=1.0, random_sampler=False)

    # per-config cross-seed result collector: {label: {"acc": [...], "div": [...]}}
    results = {label: {"acc": [], "div": []} for label, _, _ in CONFIGS}

    for seed in SEEDS:
        print(f"\n--- seed {seed} ---")
        heads = train_modal_heads(base_model, train_loader, args, device, seed)
        for label, eps, lam in CONFIGS:
            acc, div = run_config(base_model, heads, test_loader, eps, lam, device)
            results[label]["acc"].append(acc)
            results[label]["div"].append(div)
            print(f"  {label:<22} acc={acc:.4f}  div={div:.4f}")

    # --- aggregate statistics across seeds ---
    print(f"\n========== [{DATASET}] summary ({len(SEEDS)} seeds) ==========")
    print(f"{'Config':<24}{'Accuracy (mean±std)':>24}{'Divergence (mean±std)':>26}")
    print("-" * 72)
    summary = {}
    for label, _, _ in CONFIGS:
        accs = np.array(results[label]["acc"])
        divs = np.array(results[label]["div"])
        summary[label] = {
            "acc_mean": float(accs.mean()), "acc_std": float(accs.std()),
            "div_mean": float(divs.mean()), "div_std": float(divs.std()),
        }
        print(f"{label:<24}{accs.mean():>10.4f} ± {accs.std():.4f}"
              f"{divs.mean():>14.4f} ± {divs.std():.4f}")

    # persist results
    save_dir = f"/home/ygz/NetMambaPlus/output/{DATASET}/multiseed"
    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, "multiseed_maaa.json"), "w") as f:
        json.dump({"seeds": SEEDS, "raw": results, "summary": summary}, f, indent=2)
        print(f"Results saved to: {save_dir}/multiseed_maaa.json")


if __name__ == "__main__":
    main()