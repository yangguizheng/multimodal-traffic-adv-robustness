"""
cmcd_auc.py — Supplementary CMCD evaluation: ROC-AUC and PR-AUC.

Modal-head weights are loaded from output/<dataset>/cmcd/cmcd_heads.pth.
Model args are read from the corresponding fgt_base checkpoint.

Usage:
  PYTHONPATH=src python cmcd_auc.py
"""

import torch, torch.nn.functional as F
import os, json, sys
import numpy as np
sys.path.insert(0, "/home/ygz/NetMambaPlus")

try:
    from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
except ImportError:
    os.system("pip install scikit-learn --break-system-packages -q")
    from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve


def js_divergence(p, q):
    m = 0.5 * (p + q)
    return (0.5 * F.kl_div(m.log(), p, reduction='none').sum(-1) +
            0.5 * F.kl_div(m.log(), q, reduction='none').sum(-1))

def cross_modal_divergence(bl, sl, il):
    bp = F.softmax(bl, -1); sp = F.softmax(sl, -1); ip = F.softmax(il, -1)
    return (js_divergence(bp, sp) + js_divergence(bp, ip) + js_divergence(sp, ip)) / 3.0

def pgd_attack(model, x_byte, x_size, x_interval, labels,
               epsilon=0.3, num_steps=10, device="cuda"):
    import torch.nn as nn
    model.eval(); criterion = nn.CrossEntropyLoss(); alpha = epsilon / 4
    x_byte = x_byte.float().to(device)
    x_adv = x_byte.clone().detach()
    mask = torch.zeros_like(x_byte)
    for p in range(x_byte.shape[-1] // 320):
        mask[..., p*320+80:(p+1)*320] = 1.0
    for _ in range(num_steps):
        x_adv.requires_grad = True
        loss = criterion(model(x_adv, x_size, x_interval)["logits"], labels)
        grad = torch.autograd.grad(loss, x_adv)[0]
        x_adv = x_adv.detach() + alpha * grad.sign() * mask
        x_adv = torch.clamp(x_byte + torch.clamp(x_adv-x_byte,-epsilon,epsilon)*mask,-1,1)
    return x_adv.detach()


def run_one_dataset(dataset, device):
    base_ckpt  = f"/home/ygz/NetMambaPlus/output/{dataset}/fgt_base/checkpoint-best.pth"

    heads_ckpt = f"/home/ygz/NetMambaPlus/output/{dataset}/cmcd/cmcd_heads.pth"

    for p, label in [(base_ckpt, "fgt_base checkpoint"), (heads_ckpt, "cmcd_heads.pth")]:
        if not os.path.exists(p):
            print(f"[skip] {dataset}: {label} not found at {p}")
            return None

            print(f"\n{'='*52}\n{dataset}\n{'='*52}")

    # load args from the fgt_base checkpoint
    base_checkpoint = torch.load(base_ckpt, map_location="cpu", weights_only=False)
    args = base_checkpoint["args"]
    args.device = device; args.num_workers = 4; args.pin_mem = True

    from util.loader_model import get_model_classifier
    from util.loader_data import get_data_loader
    from cross_modal_consistency import ModalClassifier

    model = get_model_classifier(args)
    model.load_state_dict(base_checkpoint["model"], strict=False)
    model = model.to(device); model.eval()

    # load per-modality classification heads
    heads = torch.load(heads_ckpt, map_location="cpu", weights_only=False)
    feat_dim = 192
    byte_clf = ModalClassifier(feat_dim, args.nb_classes).to(device)
    size_clf = ModalClassifier(feat_dim, args.nb_classes).to(device)
    iat_clf  = ModalClassifier(feat_dim, args.nb_classes).to(device)
    byte_clf.load_state_dict(heads["byte_classifier"]); byte_clf.eval()
    size_clf.load_state_dict(heads["size_classifier"]); size_clf.eval()
    iat_clf.load_state_dict(heads["iat_classifier"]);   iat_clf.eval()

    test_loader, _ = get_data_loader(
        args, data_path=os.path.join(args.data_path, "data-test.json"),
        data_ratio=1.0, random_sampler=False)
    print(f"Test set: {len(test_loader.dataset)} samples")

    clean_divs, adv_divs = [], []
    for x_byte, x_size, x_interval, labels in test_loader:
        x_byte = x_byte.to(device); x_size = x_size.to(device)
        x_interval = x_interval.to(device); labels = labels.to(device)

        with torch.no_grad():
            out = model(x_byte.float(), x_size, x_interval)
            clean_divs.extend(cross_modal_divergence(
                byte_clf(out["byte_feat"]),
                size_clf(out["size_feat"]),
                iat_clf(out["iat_feat"])).cpu().tolist())

        x_adv = pgd_attack(model, x_byte, x_size, x_interval, labels, device=device)
        with torch.no_grad():
            out2 = model(x_adv, x_size, x_interval)
            adv_divs.extend(cross_modal_divergence(
                byte_clf(out2["byte_feat"]),
                size_clf(out2["size_feat"]),
                iat_clf(out2["iat_feat"])).cpu().tolist())

    y_true  = np.array([0]*len(clean_divs) + [1]*len(adv_divs))
    y_score = np.array(clean_divs + adv_divs)

    roc_auc = roc_auc_score(y_true, y_score)
    pr_auc  = average_precision_score(y_true, y_score)

    # best TPR subject to FPR <= 5% (matches threshold selection in cmcd_auc_valid.py)
    fprs, tprs, _ = roc_curve(y_true, y_score)
    mask5 = fprs <= 0.05
    best_tpr = float(tprs[mask5][-1]) if mask5.any() else float(tprs[1])
    best_fpr = float(fprs[mask5][-1]) if mask5.any() else float(fprs[1])

    result = {
        "dataset": dataset,
        "ROC_AUC": round(roc_auc, 4),
        "PR_AUC":  round(pr_auc,  4),
        "mean_clean_div": round(float(np.mean(clean_divs)), 4),
        "mean_adv_div":   round(float(np.mean(adv_divs)),   4),
        "best_TPR_at_FPR5pct": round(best_tpr, 4),
        "corresponding_FPR":   round(best_fpr, 4),
    }
    print(f"  ROC-AUC : {roc_auc:.4f}")
    print(f"  PR-AUC  : {pr_auc:.4f}")
    print(f"  Best TPR (FPR≤5%): {best_tpr:.4f}  (FPR={best_fpr:.4f})")
    return result


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    datasets = ["ciciot2022", "cipherspectrum", "cstnet-tls1.3", "iscxvpn"]
    all_results = []
    for ds in datasets:
        try:
            r = run_one_dataset(ds, device)
            if r: all_results.append(r)
        except Exception as e:
            print(f"[error] {ds}: {repr(e)}")
            import traceback; traceback.print_exc()

    out = "/home/ygz/NetMambaPlus/output/cmcd_auc_results.json"
    json.dump(all_results, open(out,"w"), indent=2, ensure_ascii=False)
    print(f"Done. Results written to: {out}")

if __name__ == "__main__":
    main()