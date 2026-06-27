"""
cross_modal_consistency.py — Cross-Modal Consistency Detection (CMCD) module.

Motivation: the byte modality (packet payload) is the only modality that can
be perturbed by a payload-constrained adversary; packet sizes and IATs are
left unchanged.  On clean inputs all three modal heads agree; adversarial
perturbation of the byte modality causes its predictions to diverge from those
of the size and IAT heads.

Two usage modes:
  Usage A (detector):    attach a lightweight classification head to each
                         modality; detect adversarial samples by thresholding
                         the average pairwise JS divergence.
  Usage B (regulariser): add a consistency loss term during training to
                         suppress inter-modal divergence.

x_byte shape: [B, 1, 1, 1600], normalised to [-1, 1].
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import json


# ============================================================
# --- Part 1: per-modality lightweight classification head ---
# ============================================================
class ModalClassifier(nn.Module):
    """
    Lightweight MLP head for a single modality.
    Input:  [B, D] modality feature (byte_feat / size_feat / iat_feat)
    Output: [B, num_classes] logits
    """
    def __init__(self, feat_dim, num_classes):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(feat_dim, feat_dim // 2),
            nn.ReLU(),
            nn.Linear(feat_dim // 2, num_classes),
        )

    def forward(self, x):
        return self.head(x)


# ============================================================
# --- Part 2: JS divergence utilities ---
# ============================================================
def js_divergence(p, q):
    """
    Jensen-Shannon divergence between two distributions.
    p, q: [B, num_classes], must be valid probability distributions (post-softmax)
    Returns: [B] per-sample JS divergence in [0, 1]; higher means more disagreement.
    """
    m = 0.5 * (p + q)
    js = 0.5 * F.kl_div(m.log(), p, reduction='none').sum(dim=-1) + \
         0.5 * F.kl_div(m.log(), q, reduction='none').sum(dim=-1)
    return js


def cross_modal_divergence(byte_logits, size_logits, iat_logits):
    """
    Mean pairwise JS divergence across the three modal predictions (divergence score).
    """
    byte_prob = F.softmax(byte_logits, dim=-1)
    size_prob = F.softmax(size_logits, dim=-1)
    iat_prob  = F.softmax(iat_logits,  dim=-1)

    js_bs = js_divergence(byte_prob, size_prob)
    js_bi = js_divergence(byte_prob, iat_prob)
    js_si = js_divergence(size_prob, iat_prob)

    avg_js = (js_bs + js_bi + js_si) / 3.0
    return avg_js


# ============================================================
# --- Part 3: CMCD detector (Usage A) ---
# ============================================================
class CMCDDetector(nn.Module):
    """Cross-Modal Consistency Detector."""
    def __init__(self, base_model, feat_dim, num_classes):
        super().__init__()
        self.base_model = base_model
        self.byte_classifier  = ModalClassifier(feat_dim, num_classes)
        self.size_classifier  = ModalClassifier(feat_dim, num_classes)
        self.iat_classifier   = ModalClassifier(feat_dim, num_classes)

    def forward(self, x_byte, x_size, x_iat):
        outputs = self.base_model(x_byte, x_size, x_iat)
        byte_feat = outputs["byte_feat"]
        size_feat = outputs["size_feat"]
        iat_feat  = outputs["iat_feat"]
        main_logits = outputs["logits"]

        byte_logits = self.byte_classifier(byte_feat)
        size_logits = self.size_classifier(size_feat)
        iat_logits  = self.iat_classifier(iat_feat)

        divergence = cross_modal_divergence(byte_logits, size_logits, iat_logits)

        return {
            "logits": main_logits,
            "byte_logits": byte_logits,
            "size_logits": size_logits,
            "iat_logits": iat_logits,
            "divergence": divergence,
        }

    def detect(self, x_byte, x_size, x_iat, threshold=0.1):
        """Return per-sample adversarial flags and raw divergence scores."""
        with torch.no_grad():
            outputs = self.forward(x_byte, x_size, x_iat)
            is_adv = outputs["divergence"] > threshold
        return is_adv, outputs["divergence"]


# ============================================================
# --- Part 4: entry point (trains modal heads and reports divergence statistics) ---
# ============================================================
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # load pre-trained backbone
    ckpt_path = "/home/ygz/NetMambaPlus/output/iscxvpn/fgt_base/checkpoint-best.pth"
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    args = checkpoint["args"]
    args.device = device
    args.num_workers = 4
    args.pin_mem = True
    args.data_ratio = 1.0

    from util.loader_model import get_model_classifier
    from util.loader_data import get_data_loader

    base_model = get_model_classifier(args)
    base_model.load_state_dict(checkpoint["model"], strict=False)
    base_model = base_model.to(device)
    base_model.eval()

    # freeze backbone; only modal heads are trained
    for param in base_model.parameters():
        param.requires_grad = False
        print("Backbone loaded and frozen.")

    # build CMCD detector
    feat_dim = 192
    detector = CMCDDetector(base_model, feat_dim=feat_dim, num_classes=args.nb_classes)
    detector = detector.to(device)

    # build data loaders
    train_loader, _ = get_data_loader(
        args,
        data_path=os.path.join(args.data_path, "data-train.json"),
        data_ratio=1.0,
        random_sampler=True,
    )
    test_loader, _ = get_data_loader(
        args,
        data_path=os.path.join(args.data_path, "data-test.json"),
        data_ratio=1.0,
        random_sampler=False,
    )
    print(f"Train: {len(train_loader.dataset)} | Test: {len(test_loader.dataset)}")

    # ============================================================
    # -- stage 1: train per-modality classification heads --
    # ============================================================
    print("\n--- Stage 1: training modal heads ---")

    optimizer = torch.optim.Adam([
        {'params': detector.byte_classifier.parameters()},
        {'params': detector.size_classifier.parameters()},
        {'params': detector.iat_classifier.parameters()},
    ], lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    train_epochs = 10
    for epoch in range(train_epochs):
        detector.train()
        base_model.eval()
        total_loss = 0.0
        correct_byte, correct_size, correct_iat = 0, 0, 0
        total = 0

        for x_byte, x_size, x_interval, labels in train_loader:
            x_byte = x_byte.to(device)
            x_size = x_size.to(device)
            x_interval = x_interval.to(device)
            labels = labels.to(device)

            outputs = detector(x_byte.float(), x_size, x_interval)

            loss_byte = criterion(outputs["byte_logits"], labels)
            loss_size = criterion(outputs["size_logits"], labels)
            loss_iat  = criterion(outputs["iat_logits"],  labels)
            loss = (loss_byte + loss_size + loss_iat) / 3.0

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            correct_byte += (outputs["byte_logits"].argmax(1) == labels).sum().item()
            correct_size += (outputs["size_logits"].argmax(1) == labels).sum().item()
            correct_iat  += (outputs["iat_logits"].argmax(1)  == labels).sum().item()
            total += labels.size(0)
            total_loss += loss.item()

        print(f"Epoch {epoch+1}/{train_epochs} | loss={total_loss/len(train_loader):.4f} | "
              f"byte_acc={correct_byte/total:.4f} | "
              f"size_acc={correct_size/total:.4f} | "
              f"iat_acc={correct_iat/total:.4f}")

    # persist trained modal heads
    save_dir = "/home/ygz/NetMambaPlus/output/iscxvpn/cmcd"
    os.makedirs(save_dir, exist_ok=True)
    torch.save({
        "byte_classifier": detector.byte_classifier.state_dict(),
        "size_classifier": detector.size_classifier.state_dict(),
        "iat_classifier":  detector.iat_classifier.state_dict(),
        "args": args,
    }, os.path.join(save_dir, "cmcd_heads.pth"))
    print(f"Modal heads saved to: {save_dir}/cmcd_heads.pth")

    # ============================================================
    # -- stage 2: divergence distribution analysis under PGD --
    # ============================================================
    print("\n--- Stage 2: divergence distribution analysis ---")

    import sys
    sys.path.insert(0, "/home/ygz/NetMambaPlus")
    from padding_attack import padding_pgd_attack

    detector.eval()
    clean_divs = []
    adv_divs = []

    # large-budget attack (epsilon=0.3) is more effective at inducing divergence
    attack_eps = 0.3

    for x_byte, x_size, x_interval, labels in test_loader:
        x_byte = x_byte.to(device)
        x_size = x_size.to(device)
        x_interval = x_interval.to(device)
        labels = labels.to(device)

        with torch.no_grad():
            out = detector(x_byte.float(), x_size, x_interval)
            clean_divs.extend(out["divergence"].cpu().tolist())

        x_byte_adv = padding_pgd_attack(
            base_model, x_byte, x_size, x_interval, labels,
            epsilon=attack_eps, device=device
        )
        with torch.no_grad():
            out_adv = detector(x_byte_adv, x_size, x_interval)
            adv_divs.extend(out_adv["divergence"].cpu().tolist())

    import numpy as np
    print(f"Clean divergence: mean={np.mean(clean_divs):.4f}  std={np.std(clean_divs):.4f}  max={np.max(clean_divs):.4f}")
    print(f"Adv divergence (eps={attack_eps}): mean={np.mean(adv_divs):.4f}  std={np.std(adv_divs):.4f}  max={np.max(adv_divs):.4f}")

    # ============================================================
    # -- stage 3: detection performance across candidate thresholds --
    # ============================================================
    print("\n--- Stage 3: detection performance at candidate thresholds ---")

    mean_clean = np.mean(clean_divs)
    mean_adv   = np.mean(adv_divs)
    mid = (mean_clean + mean_adv) / 2.0
    thresholds = sorted(set([
        round(mean_clean, 4),
        round(mid, 4),
        round(mean_adv, 4),
        0.01, 0.05, 0.1, 0.2,
    ]))

    print(f"{'Threshold':>10} | {'TPR':>8} | {'FPR':>8}")
    print("-" * 32)
    for threshold in thresholds:
        clean_arr = np.array(clean_divs)
        adv_arr   = np.array(adv_divs)
        tp = (adv_arr   > threshold).sum()
        fn = (adv_arr   <= threshold).sum()
        tn = (clean_arr <= threshold).sum()
        fp = (clean_arr > threshold).sum()
        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        print(f"{threshold:>8.4f} | {tpr:>8.4f} | {fpr:>8.4f}")

    # persist raw divergence scores
    with open(os.path.join(save_dir, "divergence.json"), "w") as f:
        json.dump({"clean": clean_divs, "adv": adv_divs, "epsilon": attack_eps}, f)
        print(f"Divergence data saved to: {save_dir}/divergence.json")


if __name__ == "__main__":
    main()