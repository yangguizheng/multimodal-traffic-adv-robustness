"""
consistency_training.py — Consistency-regularised training (CMCD usage B).

Adds a consistency regularisation term to the training loss that minimises the
average JS divergence among the three modal predictions on clean inputs, making
the fused representation more consistent and harder to destabilise via byte-only
adversarial perturbations.

Loss: L = L_cls + beta * L_consistency
  - L_cls:         cross-entropy on the main classifier output
  - L_consistency: mean pairwise JS divergence of the three modal head predictions

The backbone and all three modal heads are fine-tuned end-to-end.
x_byte shape: [B, 1, 1, 1600], normalised to [-1, 1].
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import json
import time
import datetime
import sys

sys.path.insert(0, "/home/ygz/NetMambaPlus")
from cross_modal_consistency import ModalClassifier, cross_modal_divergence


# ============================================================
# --- single-epoch consistency-regularised training ---
# ============================================================
def train_one_epoch_consistency(base_model, modal_heads, optimizer, criterion,
                                 dataloader, beta, device, epoch):
    """
    One epoch of end-to-end training: backbone + three modal heads.
    Loss = classification loss + beta * consistency loss (minimise inter-modal divergence).
    """
    base_model.train()
    for h in modal_heads.values():
        h.train()

    total_loss = 0.0
    total_cls = 0.0
    total_cons = 0.0
    correct, total = 0, 0

    for batch_idx, (x_byte, x_size, x_interval, labels) in enumerate(dataloader):
        x_byte = x_byte.to(device); x_size = x_size.to(device)
        x_interval = x_interval.to(device); labels = labels.to(device)

        outputs = base_model(x_byte.float(), x_size, x_interval)
        main_logits = outputs["logits"]

        # per-modality head predictions
        byte_logits = modal_heads["byte"](outputs["byte_feat"])
        size_logits = modal_heads["size"](outputs["size_feat"])
        iat_logits  = modal_heads["iat"](outputs["iat_feat"])

        # classification loss on main output
        loss_cls = criterion(main_logits, labels)

        # consistency loss: minimise average JS divergence across the three modal heads
        loss_cons = cross_modal_divergence(byte_logits, size_logits, iat_logits).mean()

        loss = loss_cls + beta * loss_cons

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        preds = main_logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        total_loss += loss.item()
        total_cls += loss_cls.item()
        total_cons += loss_cons.item()

        if (batch_idx + 1) % 50 == 0:
            print(f"  Epoch {epoch} [{batch_idx+1}/{len(dataloader)}] "
                  f"loss={loss.item():.4f} cls={loss_cls.item():.4f} "
                  f"cons={loss_cons.item():.4f} acc={correct/total:.4f}")

    return {
        "loss": total_loss / len(dataloader),
        "cls": total_cls / len(dataloader),
        "cons": total_cons / len(dataloader),
        "acc": correct / total,
    }


@torch.no_grad()
def evaluate(base_model, dataloader, device):
    base_model.eval()
    correct, total = 0, 0
    for x_byte, x_size, x_interval, labels in dataloader:
        x_byte = x_byte.to(device); x_size = x_size.to(device)
        x_interval = x_interval.to(device); labels = labels.to(device)
        outputs = base_model(x_byte.float(), x_size, x_interval)
        preds = outputs["logits"].argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return correct / total


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # --- configuration ---
    DATASET = "iscxvpn"  # set to the target dataset
    beta = 1.0  # consistency regularisation weight
    epochs = 20
    lr = 1e-4
    # ===================================

    ckpt_path = f"/home/ygz/NetMambaPlus/output/{DATASET}/fgt_base/checkpoint-best.pth"
    save_dir  = f"/home/ygz/NetMambaPlus/output/{DATASET}/cmcd_robust"
    os.makedirs(save_dir, exist_ok=True)

    from util.loader_model import get_model_classifier
    from util.loader_data import get_data_loader

    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    args = checkpoint["args"]
    args.device = device; args.num_workers = 4; args.pin_mem = True; args.data_ratio = 1.0

    base_model = get_model_classifier(args)
    base_model.load_state_dict(checkpoint["model"], strict=False)
    base_model = base_model.to(device)

    feat_dim = 192
    modal_heads = {
        "byte": ModalClassifier(feat_dim, args.nb_classes).to(device),
        "size": ModalClassifier(feat_dim, args.nb_classes).to(device),
        "iat":  ModalClassifier(feat_dim, args.nb_classes).to(device),
    }
    print(f"[{DATASET}] Model loaded. Starting consistency-regularised training (beta={beta})")

    train_loader, _ = get_data_loader(
        args, data_path=os.path.join(args.data_path, "data-train.json"),
        data_ratio=1.0, random_sampler=True)
    val_loader, _ = get_data_loader(
        args, data_path=os.path.join(args.data_path, "data-valid.json"),
        data_ratio=1.0, random_sampler=False)
    print(f"Train: {len(train_loader.dataset)} | Val: {len(val_loader.dataset)}")

    # optimise backbone and all three modal heads jointly
    params = list(base_model.parameters())
    for h in modal_heads.values():
        params += list(h.parameters())
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.05)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    log = []
    start = time.time()

    for epoch in range(epochs):
        print(f"\n=== Epoch {epoch+1}/{epochs} ===")
        stats = train_one_epoch_consistency(
            base_model, modal_heads, optimizer, criterion,
            train_loader, beta, device, epoch+1)
        val_acc = evaluate(base_model, val_loader, device)
        print(f"val clean acc: {val_acc:.4f} | consistency loss: {stats['cons']:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "model": base_model.state_dict(),
                "byte_classifier": modal_heads["byte"].state_dict(),
                "size_classifier": modal_heads["size"].state_dict(),
                "iat_classifier":  modal_heads["iat"].state_dict(),
                "args": args, "epoch": epoch, "val_acc": val_acc, "beta": beta,
            }, os.path.join(save_dir, "checkpoint-best.pth"))
            print(f"  => saved best model (val_acc={val_acc:.4f})")

        log.append({"epoch": epoch+1, "val_acc": val_acc,
                    "train_acc": stats["acc"], "cons_loss": stats["cons"]})

    with open(os.path.join(save_dir, "consistency_train_log.json"), "w") as f:
        json.dump(log, f, indent=2)

    elapsed = str(datetime.timedelta(seconds=int(time.time() - start)))
    print(f"\nConsistency-regularised training complete. Elapsed: {elapsed}. Best val acc: {best_val_acc:.4f}")
    print(f"Checkpoint saved to: {save_dir}/checkpoint-best.pth")


if __name__ == "__main__":
    main()