"""
cmcd_auc_valid.py — CMCD detection evaluation with validation-set threshold selection.

To avoid test-set leakage the decision threshold is chosen on data-valid.json under
the constraint FPR <= 5%; the fixed threshold is then applied to data-test.json for
the final TPR / FPR report.  ROC-AUC and PR-AUC are threshold-independent and are
computed directly on the test split.

Usage:
  PYTHONPATH=src python cmcd_auc_valid.py
"""

import torch, torch.nn.functional as F
import os, json, sys
import numpy as np
sys.path.insert(0, "/home/ygz/NetMambaPlus")

try:
    from sklearn.metrics import roc_auc_score, average_precision_score
except ImportError:
    os.system("pip install scikit-learn --break-system-packages -q")
    from sklearn.metrics import roc_auc_score, average_precision_score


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


def collect_divergences(model, byte_clf, size_clf, iat_clf, loader, device, attack_eps=0.3):
    """Collect per-sample clean and adversarial divergence scores for one data split."""
    clean_divs, adv_divs = [], []
    for x_byte, x_size, x_interval, labels in loader:
        x_byte = x_byte.to(device); x_size = x_size.to(device)
        x_interval = x_interval.to(device); labels = labels.to(device)
        with torch.no_grad():
            out = model(x_byte.float(), x_size, x_interval)
            clean_divs.extend(cross_modal_divergence(
                byte_clf(out["byte_feat"]), size_clf(out["size_feat"]),
                iat_clf(out["iat_feat"])).cpu().tolist())
        x_adv = pgd_attack(model, x_byte, x_size, x_interval, labels,
                           epsilon=attack_eps, device=device)
        with torch.no_grad():
            out2 = model(x_adv, x_size, x_interval)
            adv_divs.extend(cross_modal_divergence(
                byte_clf(out2["byte_feat"]), size_clf(out2["size_feat"]),
                iat_clf(out2["iat_feat"])).cpu().tolist())
    return clean_divs, adv_divs


def select_threshold_on_valid(clean_divs, adv_divs, fpr_cap=0.05):
    """Select the threshold that maximises TPR subject to FPR <= fpr_cap on the validation split."""
    clean = np.array(clean_divs); adv = np.array(adv_divs)
    # dense quantile grid over the joint score distribution
    allv = np.concatenate([clean, adv])
    candidates = np.unique(np.quantile(allv, np.linspace(0, 1, 500)))
    best_thr, best_tpr = None, -1.0
    for thr in candidates:
        tpr = (adv > thr).mean()
        fpr = (clean > thr).mean()
        if fpr <= fpr_cap and tpr > best_tpr:
            best_tpr, best_thr = tpr, thr
    # edge case: no threshold satisfies the FPR constraint; fall back to highest threshold
    if best_thr is None:
        # use the threshold that minimises FPR
        best_thr = candidates[-1]
    return float(best_thr)


def run_one_dataset(dataset, device):
    base_ckpt  = f"/home/ygz/NetMambaPlus/output/{dataset}/fgt_base/checkpoint-best.pth"
    heads_ckpt = f"/home/ygz/NetMambaPlus/output/{dataset}/cmcd/cmcd_heads.pth"
    for p, label in [(base_ckpt, "fgt_base ckpt"), (heads_ckpt, "cmcd_heads.pth")]:
        if not os.path.exists(p):
            print(f"[skip] {dataset}: {label} not found at {p}"); return None

            print(f"\n{'='*54}\n{dataset}\n{'='*54}")
    base_checkpoint = torch.load(base_ckpt, map_location="cpu", weights_only=False)
    args = base_checkpoint["args"]
    args.device = device; args.num_workers = 4; args.pin_mem = True

    from util.loader_model import get_model_classifier
    from util.loader_data import get_data_loader
    from cross_modal_consistency import ModalClassifier

    model = get_model_classifier(args)
    model.load_state_dict(base_checkpoint["model"], strict=False)
    model = model.to(device); model.eval()

    heads = torch.load(heads_ckpt, map_location="cpu", weights_only=False)
    fd = 192
    byte_clf = ModalClassifier(fd, args.nb_classes).to(device); byte_clf.load_state_dict(heads["byte_classifier"]); byte_clf.eval()
    size_clf = ModalClassifier(fd, args.nb_classes).to(device); size_clf.load_state_dict(heads["size_classifier"]); size_clf.eval()
    iat_clf  = ModalClassifier(fd, args.nb_classes).to(device); iat_clf.load_state_dict(heads["iat_classifier"]);  iat_clf.eval()

    # -- stage 1: threshold selection on validation split --
    valid_loader, _ = get_data_loader(
        args, data_path=os.path.join(args.data_path, "data-valid.json"),
        data_ratio=1.0, random_sampler=False)
    print(f"Validation set: {len(valid_loader.dataset)} samples (threshold selection)")
    v_clean, v_adv = collect_divergences(model, byte_clf, size_clf, iat_clf, valid_loader, device)
    thr = select_threshold_on_valid(v_clean, v_adv, fpr_cap=0.05)
    print(f"  selected threshold (val, FPR<=5%): {thr:.6f}")

    # -- stage 2: evaluate with fixed threshold on test split --
    test_loader, _ = get_data_loader(
        args, data_path=os.path.join(args.data_path, "data-test.json"),
        data_ratio=1.0, random_sampler=False)
    print(f"Test set: {len(test_loader.dataset)} samples (final evaluation)")
    t_clean, t_adv = collect_divergences(model, byte_clf, size_clf, iat_clf, test_loader, device)

    t_clean_arr = np.array(t_clean); t_adv_arr = np.array(t_adv)
    # apply the val-selected threshold to the test split
    test_tpr = float((t_adv_arr > thr).mean())
    test_fpr = float((t_clean_arr > thr).mean())

    # threshold-independent metrics on the test split
    y_true  = np.array([0]*len(t_clean) + [1]*len(t_adv))
    y_score = np.array(t_clean + t_adv)
    roc_auc = float(roc_auc_score(y_true, y_score))
    pr_auc  = float(average_precision_score(y_true, y_score))

    result = {
        "dataset": dataset,
        "threshold_from_valid": round(thr, 6),
        "mean_clean_div_test": round(float(t_clean_arr.mean()), 4),
        "mean_adv_div_test":   round(float(t_adv_arr.mean()),   4),
        "test_TPR_at_valid_threshold": round(test_tpr, 4),
        "test_FPR_at_valid_threshold": round(test_fpr, 4),
        "ROC_AUC_test": round(roc_auc, 4),
        "PR_AUC_test":  round(pr_auc,  4),
    }
    print(f"  test TPR={test_tpr:.4f}  FPR={test_fpr:.4f}  (threshold from val)")
    print(f"  test ROC-AUC={roc_auc:.4f}  PR-AUC={pr_auc:.4f}")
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
    out = "/home/ygz/NetMambaPlus/output/cmcd_valid_threshold_results.json"
    json.dump(all_results, open(out,"w"), indent=2, ensure_ascii=False)
    print(f"Done. Results written to: {out}")

if __name__ == "__main__":
    main()