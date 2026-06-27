"""
eval_defense_robust_acc.py — Robust-accuracy evaluation for the
consistency-regularised model under PGD and MAAA.

Iterates over all four datasets automatically, records both post-attack accuracy
and cross-modal divergence for each (epsilon, lambda) configuration, and writes
results to a JSON file.

Usage:
  PYTHONPATH=src python eval_defense_robust_acc.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import json
import numpy as np
import sys

sys.path.insert(0, "/home/ygz/NetMambaPlus")


# ============================================================
# --- JS divergence utilities (identical to modal_aware_attack.py) ---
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
# --- MAAA attack (identical implementation to modal_aware_attack.py) ---
# ============================================================
def modal_aware_attack(model, modal_classifiers,
                       x_byte, x_size, x_interval, labels,
                       epsilon=0.1, alpha=None, num_steps=10,
                       lambda_div=1.0, device="cuda"):
    model.eval()
    for clf in modal_classifiers.values():
        clf.eval()
    criterion = nn.CrossEntropyLoss()
    if alpha is None:
        alpha = epsilon / 4

    x_byte = x_byte.float().to(device)
    x_byte_adv = x_byte.clone().detach()
    seq_len = x_byte.shape[-1]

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
        byte_logits = modal_classifiers["byte"](outputs["byte_feat"])
        size_logits = modal_classifiers["size"](outputs["size_feat"])
        iat_logits  = modal_classifiers["iat"](outputs["iat_feat"])

        loss_cls = criterion(main_logits, labels)
        size_prob_detach = F.softmax(size_logits.detach(), dim=-1)
        iat_prob_detach  = F.softmax(iat_logits.detach(),  dim=-1)
        byte_log_prob    = F.log_softmax(byte_logits, dim=-1)
        loss_div = (
            F.kl_div(byte_log_prob, size_prob_detach, reduction='batchmean') +
            F.kl_div(byte_log_prob, iat_prob_detach,  reduction='batchmean')
        )
        loss = loss_cls + lambda_div * loss_div
        grad = torch.autograd.grad(loss, x_byte_adv,
                                   retain_graph=False, create_graph=False)[0]
        x_byte_adv = x_byte_adv.detach() + alpha * grad.sign() * mask
        perturbation = torch.clamp(x_byte_adv - x_byte, min=-epsilon, max=epsilon)
        x_byte_adv = torch.clamp(x_byte + perturbation * mask, min=-1.0, max=1.0)

    return x_byte_adv.detach()


@torch.no_grad()
def evaluate_clean(model, dataloader, device="cuda"):
    model.eval()
    correct, total = 0, 0
    for x_byte, x_size, x_interval, labels in dataloader:
        x_byte = x_byte.to(device); x_size = x_size.to(device)
        x_interval = x_interval.to(device); labels = labels.to(device)
        outputs = model(x_byte.float(), x_size, x_interval)
        preds = outputs["logits"].argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return correct / total


def evaluate_attack(model, modal_classifiers, dataloader,
                    epsilon=0.1, lambda_div=0.0, device="cuda"):
    """Return (post-attack accuracy, mean divergence) for a given attack configuration."""
    model.eval()
    correct, total = 0, 0
    all_divs = []
    for x_byte, x_size, x_interval, labels in dataloader:
        x_byte = x_byte.to(device); x_size = x_size.to(device)
        x_interval = x_interval.to(device); labels = labels.to(device)
        x_byte_adv = modal_aware_attack(
            model, modal_classifiers, x_byte, x_size, x_interval, labels,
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
    return correct / total, float(np.mean(all_divs))


# ============================================================
# --- per-dataset evaluation ---
# ============================================================
def run_one_dataset(dataset, device):
    ckpt_path = f"/home/ygz/NetMambaPlus/output/{dataset}/cmcd_robust/checkpoint-best.pth"
    if not os.path.exists(ckpt_path):
        print(f"[skip] {dataset}: checkpoint not found at {ckpt_path}")
        return None

        print(f"\n{'='*64}\n{dataset}\n{'='*64}")
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    args = checkpoint["args"]
    args.device = device
    args.num_workers = 4
    args.pin_mem = True

    from util.loader_model import get_model_classifier
    from util.loader_data import get_data_loader
    from cross_modal_consistency import ModalClassifier

    model = get_model_classifier(args)
    model.load_state_dict(checkpoint["model"], strict=False)
    model = model.to(device); model.eval()

    feat_dim = 192
    byte_clf = ModalClassifier(feat_dim, args.nb_classes).to(device)
    size_clf = ModalClassifier(feat_dim, args.nb_classes).to(device)
    iat_clf  = ModalClassifier(feat_dim, args.nb_classes).to(device)
    byte_clf.load_state_dict(checkpoint["byte_classifier"])
    size_clf.load_state_dict(checkpoint["size_classifier"])
    iat_clf.load_state_dict(checkpoint["iat_classifier"])
    modal_classifiers = {"byte": byte_clf, "size": size_clf, "iat": iat_clf}

    test_loader, _ = get_data_loader(
        args,
        data_path=os.path.join(args.data_path, "data-test.json"),
        data_ratio=1.0, random_sampler=False)
    n_test = len(test_loader.dataset)
    print(f"Test set: {n_test} samples")

    result = {"dataset": dataset, "n_test": n_test}

    clean_acc = evaluate_clean(model, test_loader, device)
    result["clean_acc"] = round(clean_acc, 4)
    print(f"Clean accuracy: {clean_acc:.4f}")

    print(f"\n{'Attack config':<26}{'Robust acc':>20}{'Mean div':>14}")
    print("-" * 64)

    # standard PGD at two epsilon budgets (lambda_div=0)
    for eps in [0.1, 0.3]:
        acc, div = evaluate_attack(model, modal_classifiers, test_loader,
                                   epsilon=eps, lambda_div=0.0, device=device)
        key = f"pgd_eps{eps}"
        result[key + "_acc"] = round(acc, 4)
        result[key + "_div"] = round(div, 4)
        print(f"{'PGD eps='+str(eps):<26}{acc:>20.4f}{div:>14.4f}")

    # MAAA at eps=0.3 with varying divergence weight lambda
    for lam in [0.5, 1.0, 2.0, 5.0]:
        acc, div = evaluate_attack(model, modal_classifiers, test_loader,
                                   epsilon=0.3, lambda_div=lam, device=device)
        key = f"maaa_eps0.3_lam{lam}"
        result[key + "_acc"] = round(acc, 4)
        result[key + "_div"] = round(div, 4)
        print(f"{'MAAA eps=0.3 λ='+str(lam):<26}{acc:>22.4f}{div:>14.4f}")

    return result


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    datasets = ["ciciot2022", "cipherspectrum", "cstnet-tls1.3", "iscxvpn"]

    all_results = []
    for ds in datasets:
        try:
            r = run_one_dataset(ds, device)
            if r is not None:
                all_results.append(r)
        except Exception as e:
            print(f"[error] {ds}: {repr(e)}")
            import traceback; traceback.print_exc()

    out_path = "/home/ygz/NetMambaPlus/output/defense_robust_acc_results.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\nDone. Results written to: {out_path}")



if __name__ == "__main__":
    main()