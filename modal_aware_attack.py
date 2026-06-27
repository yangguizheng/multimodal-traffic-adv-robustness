"""
modal_aware_attack.py — Modal-Aware Adversarial Attack (MAAA).

Standard PGD maximises the classification loss only.
MAAA augments PGD with a divergence-inducing term that simultaneously pushes the
byte-modal head predictions away from the size and IAT modal head predictions,
enlarging cross-modal inconsistency while still attacking accuracy.

x_byte shape: [B, 1, 1, 1600], normalised to [-1, 1].
Default configuration targets the consistency-regularised model (CMCD Usage B).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import json
import numpy as np


# ============================================================
# --- Part 1: JS divergence utilities ---
# ============================================================
def js_divergence(p, q):
    m = 0.5 * (p + q)
    js = 0.5 * F.kl_div(m.log(), p, reduction='none').sum(dim=-1) + \
         0.5 * F.kl_div(m.log(), q, reduction='none').sum(dim=-1)
    return js


def cross_modal_divergence(byte_logits, size_logits, iat_logits):
    byte_prob = F.softmax(byte_logits, dim=-1)
    size_prob = F.softmax(size_logits, dim=-1)
    iat_prob  = F.softmax(iat_logits,  dim=-1)
    js_bs = js_divergence(byte_prob, size_prob)
    js_bi = js_divergence(byte_prob, iat_prob)
    js_si = js_divergence(size_prob, iat_prob)
    return (js_bs + js_bi + js_si) / 3.0


# ============================================================
# --- Part 2: MAAA attack ---
# ============================================================
def modal_aware_attack(model, modal_classifiers,
                       x_byte, x_size, x_interval, labels,
                       epsilon=0.1, alpha=None, num_steps=10,
                       lambda_div=1.0, device="cuda"):
    """
    Modal-Aware Adversarial Attack.

    Objective: loss = loss_cls + lambda_div * loss_div
    loss_div is maximised to push byte-modal predictions away from size/IAT modal
    predictions (gradient ascent on KL divergence).
    """
    model.eval()
    for clf in modal_classifiers.values():
        clf.eval()

    criterion = nn.CrossEntropyLoss()

    if alpha is None:
        alpha = epsilon / 4

    x_byte = x_byte.float().to(device)
    x_byte_adv = x_byte.clone().detach()

    seq_len = x_byte.shape[-1]

    # payload-region mask; ellipsis notation handles arbitrary leading dims
    mask = torch.zeros_like(x_byte)
    BYTES_PER_PACKET = 320
    HEADER_LEN = 80
    num_packets = seq_len // BYTES_PER_PACKET
    for p in range(num_packets):
        payload_start = p * BYTES_PER_PACKET + HEADER_LEN
        payload_end = (p + 1) * BYTES_PER_PACKET
        mask[..., payload_start:payload_end] = 1.0

    for step in range(num_steps):
        x_byte_adv.requires_grad = True

        outputs = model(x_byte_adv, x_size, x_interval)
        main_logits = outputs["logits"]
        byte_feat   = outputs["byte_feat"]
        size_feat   = outputs["size_feat"]
        iat_feat    = outputs["iat_feat"]

        byte_logits = modal_classifiers["byte"](byte_feat)
        size_logits = modal_classifiers["size"](size_feat)
        iat_logits  = modal_classifiers["iat"](iat_feat)

        # term 1: maximise classification loss (standard PGD objective)
        loss_cls = criterion(main_logits, labels)

        # term 2: maximise KL divergence between byte head and size/IAT heads
        size_prob_detach = F.softmax(size_logits.detach(), dim=-1)
        iat_prob_detach  = F.softmax(iat_logits.detach(),  dim=-1)
        byte_log_prob    = F.log_softmax(byte_logits, dim=-1)

        # no negation: gradient ascent on loss increases KL, i.e. widens byte vs size/IAT gap
        loss_div = (
            F.kl_div(byte_log_prob, size_prob_detach, reduction='batchmean') +
            F.kl_div(byte_log_prob, iat_prob_detach,  reduction='batchmean')
        )

        # combined objective
        loss = loss_cls + lambda_div * loss_div

        grad = torch.autograd.grad(loss, x_byte_adv,
                                   retain_graph=False, create_graph=False)[0]

        x_byte_adv = x_byte_adv.detach() + alpha * grad.sign() * mask
        perturbation = torch.clamp(x_byte_adv - x_byte, min=-epsilon, max=epsilon)
        x_byte_adv = torch.clamp(x_byte + perturbation * mask, min=-1.0, max=1.0)

    return x_byte_adv.detach()


# ============================================================
# --- Part 3: evaluation utilities ---
# ============================================================
@torch.no_grad()
def evaluate_clean(model, dataloader, device="cuda"):
    model.eval()
    correct, total = 0, 0
    for x_byte, x_size, x_interval, labels in dataloader:
        x_byte = x_byte.to(device)
        x_size = x_size.to(device)
        x_interval = x_interval.to(device)
        labels = labels.to(device)
        outputs = model(x_byte.float(), x_size, x_interval)
        preds = outputs["logits"].argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return correct / total


def evaluate_attack(model, modal_classifiers, dataloader,
                    attack_fn, epsilon=0.1, lambda_div=0.0, device="cuda"):
    """
    Evaluate post-attack accuracy and mean divergence.
    lambda_div=0 reduces to standard PGD; lambda_div>0 activates the MAAA divergence term.
    """
    model.eval()
    correct, total = 0, 0
    all_divs = []

    for x_byte, x_size, x_interval, labels in dataloader:
        x_byte = x_byte.to(device)
        x_size = x_size.to(device)
        x_interval = x_interval.to(device)
        labels = labels.to(device)

        x_byte_adv = attack_fn(
            model, modal_classifiers,
            x_byte, x_size, x_interval, labels,
            epsilon=epsilon, lambda_div=lambda_div, device=device)

        with torch.no_grad():
            outputs = model(x_byte_adv, x_size, x_interval)
            preds = outputs["logits"].argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            bl = modal_classifiers["byte"](outputs["byte_feat"])
            sl = modal_classifiers["size"](outputs["size_feat"])
            il = modal_classifiers["iat"](outputs["iat_feat"])
            all_divs.extend(cross_modal_divergence(bl, sl, il).cpu().tolist())

    acc = correct / total
    avg_div = float(np.mean(all_divs))
    return acc, avg_div


# ============================================================
# --- Part 4: entry point ---
# ============================================================
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ============================================================
    # load consistency-regularised model checkpoint (CMCD Usage B)
    # change ckpt_path to evaluate a different dataset
    # ============================================================
    ckpt_path = "/home/ygz/NetMambaPlus/output/iscxvpn/cmcd_robust/checkpoint-best.pth"
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    args = checkpoint["args"]
    args.device = device
    args.num_workers = 4
    args.pin_mem = True

    from util.loader_model import get_model_classifier
    from util.loader_data import get_data_loader

    model = get_model_classifier(args)
    model.load_state_dict(checkpoint["model"], strict=False)
    model = model.to(device)
    model.eval()
    print("Consistency-regularised model loaded.")

    # modal heads are stored in the same checkpoint (trained jointly in Usage B)
    import sys
    sys.path.insert(0, "/home/ygz/NetMambaPlus")
    from cross_modal_consistency import ModalClassifier

    feat_dim = 192
    byte_clf = ModalClassifier(feat_dim, args.nb_classes).to(device)
    size_clf = ModalClassifier(feat_dim, args.nb_classes).to(device)
    iat_clf  = ModalClassifier(feat_dim, args.nb_classes).to(device)
    byte_clf.load_state_dict(checkpoint["byte_classifier"])
    size_clf.load_state_dict(checkpoint["size_classifier"])
    iat_clf.load_state_dict(checkpoint["iat_classifier"])
    modal_classifiers = {"byte": byte_clf, "size": size_clf, "iat": iat_clf}
    print("Per-modality classification heads loaded.")

    # build test data loader
    test_loader, _ = get_data_loader(
        args,
        data_path=os.path.join(args.data_path, "data-test.json"),
        data_ratio=1.0,
        random_sampler=False,
    )
    print(f"Test set loaded: {len(test_loader.dataset)} samples")

    # ============================================================
    # compare standard PGD vs MAAA on the regularised model
    # ============================================================
    print("\n--- Clean accuracy baseline ---")
    clean_acc = evaluate_clean(model, test_loader, device)
    print(f"Clean accuracy: {clean_acc:.4f}")

    print("\n--- Comparison: standard PGD vs MAAA ---")
    print(f"{'Attack' :<30} {'Robust acc':>12} {'Mean div':>12}")
    print("-" * 60)

    # standard PGD (lambda_div=0) at two epsilon budgets
    for eps in [0.1, 0.3]:
        acc, avg_div = evaluate_attack(
            model, modal_classifiers, test_loader,
            modal_aware_attack, epsilon=eps, lambda_div=0.0, device=device)
        print(f"{'PGD (eps='+str(eps)+')':<30} {acc:>12.4f} {avg_div:>12.4f}")

    # MAAA at eps=0.3 with varying divergence weight
    for lam in [0.5, 1.0, 2.0, 5.0]:
        acc, avg_div = evaluate_attack(
            model, modal_classifiers, test_loader,
            modal_aware_attack, epsilon=0.3, lambda_div=lam, device=device)
        print(f"{'MAAA(eps=0.3,lam='+str(lam)+')':<30} {acc:>12.4f} {avg_div:>12.4f}")

    save_dir = os.path.dirname(ckpt_path)
    print(f"Evaluation complete. Checkpoint: {ckpt_path}")


if __name__ == "__main__":
    main()