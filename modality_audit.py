"""
modality_audit.py — Modality-dependence audit: Input-Zeroing and Feature-LOO.

Input-Zeroing: replaces one modality's input tensor with zeros at test time and
measures the resulting macro-F1 drop.  Zero-imputation places inputs off the
training distribution, so absolute magnitudes are inflated; the trustworthy signal
is the relative ranking across modalities.

Feature-LOO: removes one modality's CLS feature from the additive fusion
h = h_byte + h_size + h_iat and re-applies the classification head.  Interfaces
are auto-detected; the probe is skipped gracefully if the architecture does not
expose modality-specific features (e.g. the Mamba backbone).

Usage:
  PYTHONPATH=src python modality_audit.py \
      --ckpt_path output/<dataset>/<backbone>/checkpoint-best.pth \
      --data_path data/<dataset>
"""

import argparse
import os
import torch
import numpy as np
from sklearn.metrics import f1_score, accuracy_score


# ─────────────────────────────────────────────
# --- argument parsing ---
# ─────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="NetMamba+ Modality Audit")
    p.add_argument("--ckpt_path", type=str, required=True)
    p.add_argument("--data_path", type=str, required=True,
                   help="dataset directory containing data-test.json")
    p.add_argument("--skip_loo", action="store_true",
                   help="skip Feature-LOO and run Input-Zeroing only")
    return p.parse_args()


# ─────────────────────────────────────────────
# --- model and data loading ---
# ─────────────────────────────────────────────
def load_model_and_data(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"[load] checkpoint: {args.ckpt_path}")
    checkpoint = torch.load(args.ckpt_path, map_location="cpu", weights_only=False)
    margs = checkpoint["args"]

    # set runtime fields expected by the loader utilities
    margs.device = device
    margs.num_workers = 4
    margs.pin_mem = True
    margs.data_ratio = 1.0
    # override the data path stored in the checkpoint
    margs.data_path = args.data_path

    # build and load model
    from util.loader_model import get_model_classifier
    model = get_model_classifier(margs)
    msg = model.load_state_dict(checkpoint["model"], strict=False)
    print(f"[load] state dict: {msg}")
    model = model.to(device).eval()

    # build test data loader
    from util.loader_data import get_data_loader
    test_loader, idx2label = get_data_loader(
        margs,
        data_path=os.path.join(args.data_path, "data-test.json"),
        data_ratio=1.0,
        random_sampler=False,
    )
    print(f"[load] test set: {len(test_loader.dataset)} samples")
    return model, test_loader, device


# ─────────────────────────────────────────────
# --- Feature-LOO interface probe ---
# ─────────────────────────────────────────────
def probe_feature_loo(model, loader, device):
    """
    Probe the model with one batch to determine whether Feature-LOO is feasible:
      1. Check whether outputs contains byte_feat / size_feat / iat_feat.
      2. Identify the name of the classification head module.
    Returns (feasible, feat_keys, head_module).
    """
    feat_key_candidates = [
        ("byte_feat", "size_feat", "iat_feat"),
        ("feat_byte", "feat_size", "feat_iat"),
        ("byte_cls",  "size_cls",  "iat_cls"),
    ]
    head_name_candidates = ["head", "classifier", "fc", "cls_head", "linear", "mlp_head"]

    # run one forward pass for probing
    batch = next(iter(loader))
    x_byte, x_size, x_interval, labels = batch
    x_byte     = x_byte.to(device)
    x_size     = x_size.to(device)
    x_interval = x_interval.to(device)

    with torch.no_grad():
        outputs = model(x_byte, x_size, x_interval)

    if not isinstance(outputs, dict):
        print("[LOO probe] model output is not a dict; Feature-LOO not supported")
        return False, None, None

        print(f"[LOO probe] output keys: {list(outputs.keys())}")

    # search for modality-specific feature keys
    found_keys = None
    for cand in feat_key_candidates:
        if all(k in outputs for k in cand):
            found_keys = cand
            break
    if found_keys is None:
        print("[LOO probe] no modality feature keys found; Feature-LOO skipped")
        return False, None, None
        print(f"[LOO probe] found feature keys: {found_keys}")

    # search for classification head by common attribute names
    head_module = None
    for name in head_name_candidates:
        if hasattr(model, name):
            head_module = getattr(model, name)
            print(f"[LOO probe] classification head: model.{name}")
            break
    if head_module is None:
        print(f"[LOO probe] no classification head found (tried {head_name_candidates})")
        print(f"[LOO probe] top-level submodules: {[n for n,_ in model.named_children()]}")
        return False, found_keys, None

    # verify: re-computing logits via fused features should match the original output
    try:
        fb, fs, fi = outputs[found_keys[0]], outputs[found_keys[1]], outputs[found_keys[2]]
        fused = fb + fs + fi
        test_logits = head_module(fused)
        if test_logits.shape == outputs["logits"].shape:
            diff = (test_logits - outputs["logits"]).abs().max().item()
            print(f"[LOO probe] max logit diff (re-computed vs original): {diff:.6f}")
            if diff < 1e-3:
                print("[LOO probe] OK: additive fusion + head interface verified")
                return True, found_keys, head_module
            else:
                print("[LOO probe] WARNING: recomputed logits differ; fusion may not be purely additive. Proceeding with caution.")
                return True, found_keys, head_module
        else:
            print(f"[LOO probe] shape mismatch: {test_logits.shape} vs {outputs['logits'].shape}")
            return False, found_keys, head_module
    except Exception as e:
        print(f"[LOO probe] probe failed: {e}")
        return False, found_keys, head_module


# ─────────────────────────────────────────────
# --- single-condition evaluation ---
# ─────────────────────────────────────────────
@torch.no_grad()
def evaluate(model, loader, device,
             zero_byte=False, zero_size=False, zero_iat=False,
             loo=None, feat_keys=None, head_module=None):
    """
    loo ∈ {None, "byte", "size", "iat"}
    Input-Zeroing: zero out one modality's input tensor.
    Feature-LOO:   zero out one modality's CLS feature before the classification head.
    """
    all_preds, all_labels = [], []

    for x_byte, x_size, x_interval, labels in loader:
        x_byte     = x_byte.float().to(device)
        x_size     = x_size.float().to(device)
        x_interval = x_interval.float().to(device)
        labels     = labels.long().to(device)

        if zero_byte:
            x_byte = torch.zeros_like(x_byte)
        if zero_size:
            x_size = torch.zeros_like(x_size)
        if zero_iat:
            x_interval = torch.zeros_like(x_interval)

        outputs = model(x_byte, x_size, x_interval)

        if loo is None:
            logits = outputs["logits"]
        else:
            fb = outputs[feat_keys[0]].clone()
            fs = outputs[feat_keys[1]].clone()
            fi = outputs[feat_keys[2]].clone()
            if loo == "byte":
                fb = torch.zeros_like(fb)
            elif loo == "size":
                fs = torch.zeros_like(fs)
            elif loo == "iat":
                fi = torch.zeros_like(fi)
            logits = head_module(fb + fs + fi)

        preds = logits.argmax(dim=-1).cpu().numpy()
        all_preds.extend(preds.tolist())
        all_labels.extend(labels.cpu().numpy().tolist())

    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    acc      = accuracy_score(all_labels, all_preds)
    return macro_f1, acc


# ─────────────────────────────────────────────
# --- entry point ---
# ─────────────────────────────────────────────
def main():
    args = parse_args()
    model, loader, device = load_model_and_data(args)

    print("\n" + "=" * 64)
    print("  NetMamba+ Modality Audit")
    print(f"  Checkpoint : {args.ckpt_path}")
    print(f"  Data       : {args.data_path}")
    print("=" * 64)

    results = []

    # ── Input-Zeroing ──
    print("\n[1/2] Input-Zeroing ...")
    input_conditions = [
        ("Full (all modalities)",       dict()),
        ("Zero-byte",                   dict(zero_byte=True)),
        ("Zero-size",                   dict(zero_size=True)),
        ("Zero-IAT",                    dict(zero_iat=True)),
        ("Bytes-only (zero size+IAT)",  dict(zero_size=True, zero_iat=True)),
        ("Size-only  (zero byte+IAT)",  dict(zero_byte=True, zero_iat=True)),
        ("IAT-only   (zero byte+size)", dict(zero_byte=True, zero_size=True)),
    ]
    for name, kw in input_conditions:
        f1, acc = evaluate(model, loader, device, **kw)
        results.append((name, f1, acc))
        print(f"  {name:<40s}  macro-F1={f1:.4f}  acc={acc:.4f}")

    # ── Feature-LOO ──
    if not args.skip_loo:
        print("\n[2/2] Feature-LOO ...")
        ok, feat_keys, head_module = probe_feature_loo(model, loader, device)
        if ok:
            for loo_name, tag in [("Feature-LOO-byte", "byte"),
                                  ("Feature-LOO-size", "size"),
                                  ("Feature-LOO-IAT",  "iat")]:
                f1, acc = evaluate(model, loader, device,
                                   loo=tag, feat_keys=feat_keys, head_module=head_module)
                results.append((loo_name, f1, acc))
                print(f"  {loo_name:<40s}  macro-F1={f1:.4f}  acc={acc:.4f}")
        else:
            print("  Feature-LOO could not be executed (see probe output above).")
            print("  Input-Zeroing results are still valid for reporting modality dependence.")
    else:
        print("\n[2/2] Feature-LOO skipped (--skip_loo)")

    # --- summary ---
    print("\n" + "=" * 64)
    print("  Summary")
    print("=" * 64)
    full_f1 = results[0][1]
    print(f"  {'Condition':<40s}  {'macro-F1':>9s}  {'Accuracy':>9s}  {'delta-F1':>9s}")
    print("  " + "-" * 72)
    for name, f1, acc in results:
        d = "—" if name.startswith("Full") else f"{f1 - full_f1:+.4f}"
        print(f"  {name:<40s}  {f1:>9.4f}  {acc:>9.4f}  {d:>9s}")

    # --- save results ---
    ds = os.path.basename(args.data_path.rstrip("/"))
    bb = "fgt_base" if "fgt_base" in args.ckpt_path else \
         "mamba" if "mamba" in args.ckpt_path else "unknown"
    out_csv = f"audit_{ds}_{bb}.csv"
    with open(out_csv, "w") as f:
        f.write("condition,macro_f1,accuracy,delta_f1\n")
        for name, f1, acc in results:
            d = f1 - full_f1
            f.write(f"{name},{f1:.4f},{acc:.4f},{d:+.4f}\n")
            print(f"\n  Saved: {out_csv}")
    print("=" * 64)


if __name__ == "__main__":
    main()