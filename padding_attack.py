"""
padding_attack.py — Payload-constrained PGD attack for NetMamba+.

Perturbs only the payload region of the byte modality (80-byte headers are left
unchanged) within an l-inf epsilon ball.  x_byte is normalised with
(x - 0.5) / 0.5, so values lie in [-1, 1] and epsilon is in the same space.
"""

import torch
import torch.nn as nn
import numpy as np


# ============================================================
# --- Part 1: payload-constrained PGD attack ---
# ============================================================
def padding_pgd_attack(model, x_byte, x_size, x_interval, labels,
                       epsilon=0.06, alpha=None, num_steps=10,
                       pad_start_idx=None, device="cuda"):
    """
    Payload-constrained PGD attack.

    x_byte shape: [B, 1, 1, 1600] (4-D), normalised to [-1, 1].
    alpha defaults to epsilon / 4.
    """
    model.eval()
    criterion = nn.CrossEntropyLoss()

    # default step size: epsilon / 4
    if alpha is None:
        alpha = epsilon / 4

    x_byte = x_byte.float().to(device)
    x_byte_adv = x_byte.clone().detach()

    # sequence length in last dimension
    seq_len = x_byte.shape[-1]  # 1600

    # build payload-region mask
    mask = torch.zeros_like(x_byte)
    BYTES_PER_PACKET = 320
    HEADER_LEN = 80
    num_packets = seq_len // BYTES_PER_PACKET  # 5
    for p in range(num_packets):
        payload_start = p * BYTES_PER_PACKET + HEADER_LEN
        payload_end = (p + 1) * BYTES_PER_PACKET
        mask[..., payload_start:payload_end] = 1.0

    for step in range(num_steps):
        x_byte_adv.requires_grad = True

        outputs = model(x_byte_adv, x_size, x_interval)
        loss = criterion(outputs["logits"], labels)
        grad = torch.autograd.grad(loss, x_byte_adv,
                                   retain_graph=False, create_graph=False)[0]
        x_byte_adv = x_byte_adv.detach() + alpha * grad.sign() * mask

        # project perturbation into l-inf ball and clip to valid input range
        perturbation = torch.clamp(x_byte_adv - x_byte, min=-epsilon, max=epsilon)
        x_byte_adv = torch.clamp(x_byte + perturbation * mask, min=-1.0, max=1.0)

    return x_byte_adv.detach()


# ============================================================
# --- Part 2: evaluation utilities ---
# ============================================================
@torch.no_grad()
def evaluate_clean(model, dataloader, device="cuda"):
    """Evaluate clean-sample accuracy (baseline)."""
    model.eval()
    correct, total = 0, 0
    for x_byte, x_size, x_interval, labels in dataloader:
        x_byte = x_byte.to(device)
        x_size = x_size.to(device)
        x_interval = x_interval.to(device)
        labels = labels.to(device)

        outputs = model(x_byte, x_size, x_interval)
        preds = outputs["logits"].argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return correct / total


def evaluate_under_attack(model, dataloader, epsilon=0.06, device="cuda"):
    """Evaluate post-attack accuracy at a given epsilon budget."""
    model.eval()
    correct, total = 0, 0
    for x_byte, x_size, x_interval, labels in dataloader:
        x_byte = x_byte.to(device)
        x_size = x_size.to(device)
        x_interval = x_interval.to(device)
        labels = labels.to(device)

        x_byte_adv = padding_pgd_attack(
            model, x_byte, x_size, x_interval, labels,
            epsilon=epsilon, device=device
        )

        with torch.no_grad():
            outputs = model(x_byte_adv, x_size, x_interval)
            preds = outputs["logits"].argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return correct / total


# ============================================================
# --- Part 3: entry point ---
# ============================================================
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ============================================================
    # load args from checkpoint
    # ============================================================
    ckpt_path = "/home/ygz/NetMambaPlus/output/ciciot2022/cmcd_robust/checkpoint-best.pth"
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    args = checkpoint["args"]

    args.device = device
    args.num_workers = 4
    args.pin_mem = True
    args.data_ratio = 1.0

    # ============================================================
    # build and load model
    # ============================================================
    from util.loader_model import get_model_classifier

    model = get_model_classifier(args)
    msg = model.load_state_dict(checkpoint["model"], strict=False)
    print(f"Model loaded: {msg}")

    model = model.to(device)
    model.eval()

    # ============================================================
    # build test data loader
    # ============================================================
    from util.loader_data import get_data_loader
    import os

    test_loader, idx2label = get_data_loader(
        args,
        data_path=os.path.join(args.data_path, "data-test.json"),
        data_ratio=1.0,
        random_sampler=False,
    )
    print(f"Test set: {len(test_loader.dataset)} samples")

    # ============================================================
    # evaluate over multiple epsilon budgets
    # ============================================================
    clean_acc = evaluate_clean(model, test_loader, device)
    print(f"Clean accuracy (baseline): {clean_acc:.4f}")

    for eps in [0.1, 0.3]:
        adv_acc = evaluate_under_attack(model, test_loader, epsilon=eps, device=device)
        drop = clean_acc - adv_acc
        print(f"epsilon={eps}: post-attack acc={adv_acc:.4f}  drop={drop:.4f}")


if __name__ == "__main__":
    main()