"""
strong_attack_verify.py — Multi-restart PGD robustness verification.

Verifies that low single-run PGD drop rates for the Mamba backbone on
CSTNet-TLS1.3 and ISCXVPN reflect genuine structural robustness rather than
under-tuned attacks.

Each sample is attacked from N_RESTARTS random starting points; a sample is
counted as correctly classified only if it survives all restarts (worst-case
evaluation).  The fgt_base counterparts serve as comparison configurations.

Usage:
  PYTHONPATH=src python strong_attack_verify.py
"""

import torch
import torch.nn as nn
import os
import json
import numpy as np


# ============================================================
# --- multi-restart PGD (stronger than single-run) ---
# ============================================================
def multi_restart_pgd(model, x_byte, x_size, x_interval, labels,
                      epsilon=0.3, alpha=None, num_steps=20,
                      n_restarts=5, device="cuda"):
    """
    Multi-restart PGD on a single batch.
    Returns a boolean tensor still_correct of length B:
        True  — sample was correctly classified under every restart (robust)
        False — at least one restart caused a misclassification (worst-case)
    """
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="none")
    if alpha is None:
        alpha = epsilon / 4  # consistent with single-run experiments

    x_byte = x_byte.float().to(device)
    B = x_byte.shape[0]
    seq_len = x_byte.shape[-1]

    # payload-region mask (same construction as padding_attack.py)
    mask = torch.zeros_like(x_byte)
    BYTES_PER_PACKET, HEADER_LEN = 320, 80
    for p in range(seq_len // BYTES_PER_PACKET):
        s = p * BYTES_PER_PACKET + HEADER_LEN
        e = (p + 1) * BYTES_PER_PACKET
        mask[..., s:e] = 1.0

    # accumulate worst-case: True if fooled by any restart
    ever_fooled = torch.zeros(B, dtype=torch.bool, device=device)

    for r in range(n_restarts):
        # random starting point in [-eps, eps] (payload region only)
        if r == 0:
            # restart 0: zero initialisation (equivalent to standard PGD)
            delta0 = torch.zeros_like(x_byte)
        else:
            delta0 = (torch.rand_like(x_byte) * 2 - 1) * epsilon * mask
        x_adv = torch.clamp(x_byte + delta0, min=-1.0, max=1.0).detach()

        for step in range(num_steps):
            x_adv.requires_grad = True
            outputs = model(x_adv, x_size, x_interval)
            loss = criterion(outputs["logits"], labels).mean()
            grad = torch.autograd.grad(loss, x_adv)[0]
            x_adv = x_adv.detach() + alpha * grad.sign() * mask
            pert = torch.clamp(x_adv - x_byte, min=-epsilon, max=epsilon)
            x_adv = torch.clamp(x_byte + pert * mask, min=-1.0, max=1.0)

        with torch.no_grad():
            preds = model(x_adv, x_size, x_interval)["logits"].argmax(dim=1)
            fooled_this_restart = (preds != labels)
            ever_fooled = ever_fooled | fooled_this_restart

    still_correct = ~ever_fooled
    return still_correct


@torch.no_grad()
def evaluate_clean(model, dataloader, device="cuda"):
    model.eval()
    correct, total = 0, 0
    for x_byte, x_size, x_interval, labels in dataloader:
        x_byte = x_byte.to(device); x_size = x_size.to(device)
        x_interval = x_interval.to(device); labels = labels.to(device)
        preds = model(x_byte.float(), x_size, x_interval)["logits"].argmax(dim=1)
        correct += (preds == labels).sum().item(); total += labels.size(0)
    return correct / total


def evaluate_strong_attack(model, dataloader, epsilon, num_steps, n_restarts, device):
    model.eval()
    correct, total = 0, 0
    for x_byte, x_size, x_interval, labels in dataloader:
        x_byte = x_byte.to(device); x_size = x_size.to(device)
        x_interval = x_interval.to(device); labels = labels.to(device)
        still_correct = multi_restart_pgd(
            model, x_byte, x_size, x_interval, labels,
            epsilon=epsilon, num_steps=num_steps,
            n_restarts=n_restarts, device=device)
        correct += still_correct.sum().item()
        total += labels.size(0)
    return correct / total


# ============================================================
# --- per-configuration evaluation ---
# ============================================================
def run_one(dataset, backbone, device, num_steps, n_restarts):
    ckpt_path = f"/home/ygz/NetMambaPlus/output/{dataset}/{backbone}/checkpoint-best.pth"
    if not os.path.exists(ckpt_path):
        print(f"[skip] {dataset}/{backbone}: checkpoint not found at {ckpt_path}")
        return None

    print(f"\n{'='*64}\n{dataset} / {backbone}\n{'='*64}")
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    args = checkpoint["args"]
    args.device = device; args.num_workers = 4; args.pin_mem = True

    from util.loader_model import get_model_classifier
    from util.loader_data import get_data_loader

    model = get_model_classifier(args)
    model.load_state_dict(checkpoint["model"], strict=False)
    model = model.to(device); model.eval()

    test_loader, _ = get_data_loader(
        args, data_path=os.path.join(args.data_path, "data-test.json"),
        data_ratio=1.0, random_sampler=False)
    n_test = len(test_loader.dataset)

    clean_acc = evaluate_clean(model, test_loader, device)
    print(f"Test: {n_test} samples | clean acc: {clean_acc:.4f}")

    result = {"dataset": dataset, "backbone": backbone,
              "n_test": n_test, "clean_acc": round(clean_acc, 4)}

    # evaluate at eps=0.3 (same budget used in Table 4 single-run experiments)
    eps = 0.3
    adv_acc = evaluate_strong_attack(
        model, test_loader, epsilon=eps,
        num_steps=num_steps, n_restarts=n_restarts, device=device)
    drop = clean_acc - adv_acc
    result[f"strong_pgd_eps{eps}_acc"] = round(adv_acc, 4)
    result[f"strong_pgd_eps{eps}_drop"] = round(drop, 4)
    print(f"[strong attack: {n_restarts}-restart x {num_steps}-step PGD, eps={eps}]")
    print(f"  post-attack acc: {adv_acc:.4f}  drop: {drop:.4f} ({drop*100:.1f}%)")
    return result


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 20 steps, 5 restarts — substantially stronger than single-run 10-step PGD
    NUM_STEPS = 20
    N_RESTARTS = 5

    # primary: two low-vulnerability Mamba configurations + their fgt_base counterparts
    # to evaluate all 8 configurations, replace configs with all 4 datasets x 2 backbones
    configs = [
        ("cstnet-tls1.3", "mamba"),   # Mamba: 1.6% drop under single-run PGD
        ("iscxvpn",       "mamba"),   # Mamba: 0.1% drop under single-run PGD
        ("cstnet-tls1.3", "fgt_base"),  # comparison
        ("iscxvpn",       "fgt_base"),  # comparison
        # uncomment to include remaining datasets:
        # ("ciciot2022",     "fgt_base"), ("ciciot2022",     "mamba"),
        # ("cipherspectrum", "fgt_base"), ("cipherspectrum", "mamba"),
    ]

    all_results = []
    for ds, bb in configs:
        try:
            r = run_one(ds, bb, device, NUM_STEPS, N_RESTARTS)
            if r is not None:
                all_results.append(r)
        except Exception as e:
            print(f"[error] {ds}/{bb}: {repr(e)}")
            import traceback; traceback.print_exc()

    out_path = "/home/ygz/NetMambaPlus/output/strong_attack_results.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
        print(f"Done. Results written to: {out_path}")



if __name__ == "__main__":
    main()