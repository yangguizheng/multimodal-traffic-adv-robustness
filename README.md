# Modality-Dependence-Aware Robustness Evaluation of Multimodal Encrypted Traffic Classification

Implementation for the paper:

> **Modality-Dependence-Aware Robustness Evaluation of Multimodal Encrypted Traffic Classification: An Audit on NetMamba+**
> Guizheng Yang, Kejiu Tan, Chengdong Luo
> Center for Modern Educational Technology, Hechi University
> *Applied Sciences* (under review)

---

## Overview

This repository contains the complete implementation for our audit-first robustness study on the NetMamba+ multimodal encrypted traffic classifier. The study proceeds in three stages:

1. **Modality-dependence audit** — identify which modality (byte, packet-size, IAT) carries the decision signal for each backbone × dataset combination, and test whether post-encoder modal features are redundant.
2. **Adversarial robustness evaluation** — evaluate payload-constrained PGD and a stronger multi-restart variant; train an adversarial-training baseline.
3. **Cross-modal consistency as attack surface and defense** — design CMCD (detection probe), MAAA (divergence-inducing attack), and consistency regularization (defense).

---

## Script → Paper Table/Figure Mapping

| Paper location | Script | Notes |
|---|---|---|
| **Table 1** Dataset statistics | — | No code needed; statistics from NetMamba+ data splits |
| **Table 2** Input-zeroing audit (fgt_base + mamba) | `modality_audit.py` | Both backbones, 4 datasets |
| **Table 3** Feature-LOO audit (fgt_base only) | `modality_audit.py` | fgt_base only; mamba does not expose modal CLS features |
| **Table 4** Payload PGD accuracy | `padding_attack.py` | ε ∈ {0.1, 0.3} |
| **Table 5** 5-restart strong-attack verification | `strong_attack_verify.py` | Multi-restart PGD, worst-case over restarts |
| **Table 6** Adversarial training results | `adversarial_training.py` | Madry-style, 50% clean + 50% adversarial |
| **Table 7** CMCD TPR/FPR (validation-set threshold) | `cmcd_auc_valid.py` | Threshold selected on val split, evaluated on test split |
| **Table 8/Fig 3,4** MAAA divergence (mean ± std, 5 seeds) | `multiseed_maaa.py` | λ ∈ {0.5, 1, 2, 5} |
| **Table 9** Consistency-regularized defense under PGD | `eval_defense_robust_acc.py` | Evaluates accuracy on regularized model |
| **Table 10** MAAA on regularized model | `eval_defense_robust_acc.py` | Same script, points to regularized checkpoint |
| **Table 11** λ sweep (post-attack accuracy vs. λ) | `modal_aware_attack.py` or `multiseed_maaa.py` | *(confirm which script produced this table)* |
| **Appendix Table A5** Single-modality audit | `modality_audit.py` | Run with `--skip_loo`; Bytes-only / Size-only / IAT-only conditions |
| **Fig 2** Accuracy vs. ε curve | `plot_epsilon.py` | CICIoT2022 + fgt_base |
| **Fig 3,4** MAAA accuracy/divergence vs. λ (multi-seed) | `plot_multiseed.py` | Reads output from `multiseed_maaa.py` |
| **Fig 5** r = −0.914 scatter plot | `plot_tradeoff.py` | Intrinsic divergence vs. MAAA divergence gain |
| *(Training)* Consistency-regularized model | `consistency_training.py` | Must be run before `eval_defense_robust_acc.py` |
| *(Module)* CMCD / MAAA core functions | `cross_modal_consistency.py` | Imported by other scripts; not run directly |
| *(Supplement)* ROC-AUC / PR-AUC analysis | `cmcd_auc.py` | Supplementary AUC metrics for CMCD |

---

## Environment

- **Server**: NVIDIA RTX 4090 (24 GB), CUDA 12.9
- **Python**: 3.10 (Conda environment `MAMBA`)
- **Key packages**: PyTorch 2.x, mamba-ssm, scikit-learn, numpy

Export the environment:
```bash
conda env export -n MAMBA --no-builds > environment.yml
```

Recreate on another machine:
```bash
conda env create -f environment.yml
conda activate MAMBA
```

---

## Checkpoints and Data

This repository does **not** include trained checkpoint files (hundreds of MB each) or raw dataset files.

**Checkpoints**: Fine-tuned from official NetMamba+ pre-trained weights using the hyperparameters listed in Appendix Table A1 of the paper. Expected directory structure:

```
output/
├── ciciot2022/
│   ├── fgt_base/checkpoint-best.pth
│   └── mamba/checkpoint-best.pth
├── cipherspectrum/
│   ├── fgt_base/checkpoint-best.pth
│   └── mamba/checkpoint-best.pth
├── cstnet-tls1.3/
│   ├── fgt_base/checkpoint-best.pth
│   └── mamba/checkpoint-best.pth
└── iscxvpn/
    ├── fgt_base/checkpoint-best.pth
    └── mamba/checkpoint-best.pth
```

**Datasets**: Obtained from their respective sources. Expected structure:

```
data/
├── ciciot2022/      # 6 classes
├── cipherspectrum/  # 41 classes
├── cstnet-tls1.3/   # 120 classes
└── iscxvpn/         # 7 classes
```

Each dataset directory should contain `data-train.json`, `data-valid.json`, and `data-test.json` in the format used by NetMamba+ ([arXiv:2601.21792](https://arxiv.org/abs/2601.21792)).

Contact the corresponding author (tankejiu@hcnu.edu.cn) for access to pre-trained checkpoints if you wish to reproduce our results without re-training.

---

## Quick Start: Modality Audit (5-minute reproducibility check)

Reproduces the key result from Section V-B and Table 2 (CSTNet-TLS1.3 + fgt_base):

```bash
conda activate MAMBA
PYTHONPATH=/home/ygz/NetMambaPlus/src \
python modality_audit.py \
    --ckpt_path output/cstnet-tls1.3/fgt_base/checkpoint-best.pth \
    --data_path data/cstnet-tls1.3
```

Expected output (macro-F1):
```
Full (all modalities)   0.8307
Zero-byte               0.5492   (Δ = -0.28)
Zero-size               0.0785   (Δ = -0.75)  ← load-bearing
Zero-IAT                0.8101   (Δ = -0.02)

Feature-LOO-byte        0.8288   (Δ = -0.002)
Feature-LOO-size        0.8233   (Δ = -0.007)
Feature-LOO-IAT         0.8288   (Δ = -0.002)
```

The contrast between input-zeroing (Δ up to −0.75) and Feature-LOO (Δ ≤ 0.007) is the core observation of the paper: the size modality is load-bearing at the input level but near-redundant at the post-encoder feature level, consistent with encoder-internal information redistribution.

---

## Running the Full Experiment Pipeline

Set your PYTHONPATH once per session:
```bash
conda activate MAMBA
export PYTHONPATH=/home/ygz/NetMambaPlus/src
```

### Stage 1: Modality Audit (Tables 2, 3, A5)

```bash
# Run for each dataset × backbone combination
for ds in cstnet-tls1.3 ciciot2022 cipherspectrum iscxvpn; do
  for bb in fgt_base mamba; do
    python modality_audit.py \
      --ckpt_path output/${ds}/${bb}/checkpoint-best.pth \
      --data_path data/${ds}
  done
done
# Note: Feature-LOO is automatically skipped for the mamba backbone
# (it does not expose modality-specific CLS features).
```

### Stage 2: PGD Attack (Table 4)

```bash
python padding_attack.py
# Edit ckpt_path and epsilon inside the script to sweep datasets/backbones/ε values.
```

### Stage 3: Strong-Attack Verification (Table 5)

```bash
python strong_attack_verify.py
# 5-restart, 20-step PGD at ε = 0.3; focuses on the two near-immune mamba configurations.
```

### Stage 4: Adversarial Training (Table 6)

```bash
python adversarial_training.py
```

### Stage 5: CMCD — Train Modal Heads, Evaluate Detection (Table 7)

```bash
# The CMCD heads are trained as part of consistency_training.py or separately.
# Threshold selected on validation set, final TPR/FPR reported on test set:
python cmcd_auc_valid.py
```

### Stage 6: MAAA — Multi-Seed (Table 8, Fig 3, 4)

```bash
python multiseed_maaa.py
python plot_multiseed.py   # generates Fig 3 and 4
```

### Stage 7: Consistency Regularization (Tables 9, 10, 11)

```bash
# Step 1: Train consistency-regularized model
python consistency_training.py

# Step 2: Evaluate robust accuracy and MAAA on the regularized model
python eval_defense_robust_acc.py

# Step 3: Generate Fig 5 (r = -0.914 scatter)
python plot_tradeoff.py
```

---

## Important Notes

1. **Path convention**: All scripts assume they are run from the project root (`/home/ygz/NetMambaPlus/`) with `PYTHONPATH` pointing to `src/`. The `--ckpt_path` and `--data_path` arguments (where supported) override the hardcoded defaults.

2. **Reproducibility**: All experiments reported in the paper used a single random seed (seed 0) except for Table 8, which reports mean ± std over 5 seeds. Exact numerical results may differ slightly across hardware due to CUDA non-determinism; the relative ordering of results is stable.

3. **Mamba backbone limitation**: The Feature-LOO audit (Table 3) and the CMCD/MAAA experiments (Tables 7–11) are only applicable to the `fgt_base` (Transformer) backbone because the `mamba` backbone does not expose modality-specific CLS features. This is noted explicitly in the paper.

4. **Data availability**: All datasets used in this study are publicly available. See each dataset's original publication for download and preprocessing instructions.

---

## Citation

If you use this code, please cite:

```bibtex
@article{yang2026modality,
  title={Modality-Dependence-Aware Robustness Evaluation of Multimodal Encrypted
         Traffic Classification: An Audit on {NetMamba+}},
  author={Yang, Guizheng and Tan, Kejiu and Luo, Chengdong},
  journal={Applied Sciences},
  year={2026},
  note={Under review}
}
```

---

## License

MIT License. See `LICENSE` for details.
