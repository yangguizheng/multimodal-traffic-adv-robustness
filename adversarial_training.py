"""
adversarial_training.py — Adversarial training defense baseline for NetMamba+.

Training strategy: each mini-batch mixes 50% clean samples with 50% adversarial
samples generated on-the-fly via PGD.

Input normalisation: x_byte is normalised with (x - 0.5) / 0.5, so values lie
in [-1, 1] and epsilon is specified in the same normalised space.
"""

import torch
import torch.nn as nn
import os
import json
import time
import datetime


# ============================================================
# --- Part 1: PGD attack ---
# ============================================================
def padding_pgd_attack(model, x_byte, x_size, x_interval, labels,
                       epsilon=0.1, alpha=None, num_steps=7, device="cuda"):
    """
    Generate adversarial examples for adversarial training.

    x_byte shape: [B, 1, 1, 1600], values in [-1, 1].
    """
    model.train()
    criterion = nn.CrossEntropyLoss()

    if alpha is None:
        alpha = epsilon / 4

    x_byte = x_byte.float().to(device)
    x_byte_adv = x_byte.clone().detach()

    seq_len = x_byte.shape[-1]  # 1600

    # build payload-region mask; ellipsis notation handles arbitrary leading dims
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
        loss = criterion(outputs["logits"], labels)
        grad = torch.autograd.grad(loss, x_byte_adv,
                                   retain_graph=False, create_graph=False)[0]
        x_byte_adv = x_byte_adv.detach() + alpha * grad.sign() * mask
        perturbation = torch.clamp(x_byte_adv - x_byte, min=-epsilon, max=epsilon)
        x_byte_adv = torch.clamp(x_byte + perturbation * mask, min=-1.0, max=1.0)

    return x_byte_adv.detach()


# ============================================================
# --- Part 2: single-epoch adversarial training ---
# ============================================================
def train_one_epoch_adv(model, optimizer, criterion, dataloader,
                        epsilon=0.1, device="cuda", epoch=0):
    """
    Run one epoch of adversarial training.
    Each batch: generate adversarial examples first, then compute a mixed
    clean + adversarial loss (equal weighting).
    """
    model.train()
    total_loss = 0.0
    correct_clean = 0
    correct_adv = 0
    total = 0

    for batch_idx, (x_byte, x_size, x_interval, labels) in enumerate(dataloader):
        x_byte = x_byte.to(device)
        x_size = x_size.to(device)
        x_interval = x_interval.to(device)
        labels = labels.to(device)

        # generate adversarial examples for this batch
        model.eval()
        x_byte_adv = padding_pgd_attack(
            model, x_byte, x_size, x_interval, labels,
            epsilon=epsilon, device=device
        )
        model.train()

        # forward pass on clean inputs
        outputs_clean = model(x_byte.float(), x_size, x_interval)
        loss_clean = criterion(outputs_clean["logits"], labels)

        # forward pass on adversarial inputs
        outputs_adv = model(x_byte_adv, x_size, x_interval)
        loss_adv = criterion(outputs_adv["logits"], labels)

        # mixed loss: equal weight on clean and adversarial
        loss = 0.5 * loss_clean + 0.5 * loss_adv

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # track per-batch accuracy
        preds_clean = outputs_clean["logits"].argmax(dim=1)
        preds_adv = outputs_adv["logits"].argmax(dim=1)
        correct_clean += (preds_clean == labels).sum().item()
        correct_adv += (preds_adv == labels).sum().item()
        total += labels.size(0)
        total_loss += loss.item()

        if (batch_idx + 1) % 20 == 0:
            print(f"  Epoch {epoch} [{batch_idx+1}/{len(dataloader)}] "
                  f"loss={loss.item():.4f} "
                  f"clean_acc={correct_clean/total:.4f} "
                  f"adv_acc={correct_adv/total:.4f}")

    return {
        "loss": total_loss / len(dataloader),
        "clean_acc": correct_clean / total,
        "adv_acc": correct_adv / total,
    }


# ============================================================
# --- Part 3: clean-accuracy evaluation ---
# ============================================================
@torch.no_grad()
def evaluate(model, dataloader, device="cuda"):
    """Evaluate clean-sample accuracy on the given dataloader."""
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


# ============================================================
# --- Part 4: entry point ---
# ============================================================
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ============================================================
    # --- configuration ---
    # ============================================================
    ckpt_path = "/home/ygz/NetMambaPlus/output/iscxvpn/mamba/checkpoint-best.pth"
    save_dir  = "/home/ygz/NetMambaPlus/output/iscxvpn/mamba_adv"
    os.makedirs(save_dir, exist_ok=True)

    # training hyperparameters
    adv_epochs = 20
    epsilon = 0.1  # normalised-space budget (small perturbation regime)
    lr = 1e-4

    # ============================================================
    # --- load model ---
    # ============================================================
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    args = checkpoint["args"]
    args.device = device
    args.num_workers = 4
    args.pin_mem = True
    args.data_ratio = 1.0

    from util.loader_model import get_model_classifier
    model = get_model_classifier(args)
    model.load_state_dict(checkpoint["model"], strict=False)
    model = model.to(device)
    print(f"Model loaded. Starting adversarial training (epsilon={epsilon}, normalised space)")

    # ============================================================
    # --- build data loaders ---
    # ============================================================
    from util.loader_data import get_data_loader

    train_loader, _ = get_data_loader(
        args,
        data_path=os.path.join(args.data_path, "data-train.json"),
        data_ratio=1.0,
        random_sampler=True,
    )
    val_loader, _ = get_data_loader(
        args,
        data_path=os.path.join(args.data_path, "data-valid.json"),
        data_ratio=1.0,
        random_sampler=False,
    )
    print(f"Train: {len(train_loader.dataset)} samples | Val: {len(val_loader.dataset)} samples")

    # ============================================================
    # --- training loop ---
    # ============================================================
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    start_time = time.time()
    log = []

    for epoch in range(adv_epochs):
        print(f"\n=== Epoch {epoch+1}/{adv_epochs} ===")

        train_stats = train_one_epoch_adv(
            model, optimizer, criterion, train_loader,
            epsilon=epsilon, device=device, epoch=epoch+1
        )
        val_acc = evaluate(model, val_loader, device)

        print(f"val clean acc: {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "model": model.state_dict(),
                "args": args,
                "epoch": epoch,
                "val_acc": val_acc,
            }, os.path.join(save_dir, "checkpoint-best.pth"))
            print(f"  => saved best model (val_acc={val_acc:.4f})")

        log.append({
            "epoch": epoch + 1,
            "train_loss": train_stats["loss"],
            "train_clean_acc": train_stats["clean_acc"],
            "train_adv_acc": train_stats["adv_acc"],
            "val_acc": val_acc,
        })

    with open(os.path.join(save_dir, "adv_train_log.json"), "w") as f:
        json.dump(log, f, indent=2)

    total_time = str(datetime.timedelta(seconds=int(time.time() - start_time)))
    print(f"\nAdversarial training complete. Elapsed: {total_time}")
    print(f"Best val accuracy: {best_val_acc:.4f}")
    print(f"Checkpoint saved to: {save_dir}/checkpoint-best.pth")


if __name__ == "__main__":
    main()