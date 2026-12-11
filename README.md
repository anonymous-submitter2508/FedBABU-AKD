# FedBABU-AKD

**Enhancing FedBABU with Confidence-Guided Adaptive Knowledge Distillation for Heterogeneous and Imbalanced Medical Data**

> **Anonymous submission.** This repository accompanies a paper under double-blind review. Author names, affiliations and identifying links have been removed on purpose.

FedBABU-AKD is a personalized federated learning method for skin lesion classification under label skew and class imbalance. It extends [FedBABU](https://openreview.net/forum?id=HuaYQfggn5u) with **adaptive knowledge distillation (AKD)**: during personalization, each client measures how reliable the federated teacher is for each of its classes, using only its own training data, and sets the distillation strength accordingly. No public dataset and no global class statistics are needed.

---

## Method overview

**Phase 1: Federated representation learning**
- EfficientNet-B0 backbone (ImageNet initialization) with a linear head.
- As in FedBABU, the head stays frozen at its random initialization, and only the backbone is trained and aggregated.
- As in FedBN, batch-normalization parameters and statistics stay **local** to each client. Only non-BN parameters are averaged.
- Class-weighted cross-entropy with weights proportional to 1/n_k, normalized to an average of 1.

**Phase 2: Personalization (on each client)**
1. **Teacher and student.** The frozen teacher is the aggregated backbone plus the client's own BN statistics. The student is the client's final federated model.
2. **Class confidence.** For each class *k*, compute the teacher's mean confidence margin *C_k* on the local training data. Turn the *C_k* into class weights with a softmax at temperature τ_conf, and compute a client trust score κ ∈ [0.2, 1].
3. **Stage 1: head warm-up.** Freeze the backbone and train only the head.
4. **Stage 2: confidence-guided fine-tuning.** Train the whole model with
   `ℓ = (1 − w̃ᵢ)·CE + w̃ᵢ·T²·KL(teacher ‖ student)`, where `w̃ᵢ = min(ω_{yᵢ}·κ, 0.4)`.

---

## Repository structure

```
.
├── Notebooks/
│   ├── fedbn_akd_ham10000.ipynb               # FedBABU-AKD, FedBN, HAM10000
│   ├── fedbn_fedbabu_ham10000.ipynb           # FedBABU baseline, FedBN, HAM10000
│   ├── fedbn_akd_bcn.ipynb                    # FedBABU-AKD, FedBN, BCN archive
│   ├── fedbn_fedbabu_bcn.ipynb                # FedBABU baseline, FedBN, BCN archive
│   ├── Fedbabuakd_bn_isic2019.ipynb           # FedBABU-AKD, FedBN, ISIC 2019
│   ├── fedbn_fedbabu_isic2019.ipynb           # FedBABU baseline, FedBN, ISIC 2019
│   ├── Fedbabuakd_bn_isic.ipynb               # FedBABU-AKD, ISIC 2019 experiments
│   ├── Fedbabu_baseline_isic19.ipynb          # FedBABU baseline, ISIC 2019 experiments
│   ├── ablation-study-effect-of-head-warm-up.ipynb  # Ablation of the head warm-up stage
│   ├── mia_audit_fedbn_akd.ipynb              # Membership-inference audit, FedBN backbone
│   └── mia_audit_fedavg_akd.ipynb             # Membership-inference audit, FedAvg backbone
│   ├── Benchmark_body_models.ipynb            # Backbone benchmark: EfficientNet-B0, MobileNet-V2, ResNet-18
│
└── Results_Experiments/
    ├── fedbn_akd/                    # FedBABU-AKD on HAM10000 (FedBN), including the MIA audit
    ├── fedbn_fedbabu/                # FedBABU baseline on HAM10000 (FedBN)
    └── fedbn_fedbabu_isic2019/       # FedBABU baseline on ISIC 2019 (FedBN)
        ├── checkpoints/alpha{α}_seed{s}/
        │   ├── eval_client{1,2,3}.json     # Per-client metrics
        │   ├── preds_client{1,2,3}.npz     # Per-client predictions on local and global test data
        │   └── splits.npz                  # Exact client partitions, for reproducibility
        ├── figures/                        # Confusion matrices, per-class F1, reliability diagrams
        ├── results/                        # Summary tables, bootstrap CIs and statistical tests
        └── privacy_mia/                    # Membership-inference results (fedbn_akd only)
```

### Where each paper result comes from

| Paper section / table | Notebook(s) |
|---|---|
| §4.5, Table 3: backbone selection | `Benchmark_body_models.ipynb` |
| §5.2, Table 5: head warm-up ablation | `ablation-study-effect-of-head-warm-up.ipynb` |
| §5.3, Table 10: ISIC 2019 under FedAvg | `Fedbabuakd_bn_isic.ipynb`, `Fedbabu_baseline_isic19.ipynb` |
| §5.4, Tables 6–7, Figs. 2–3: HAM10000 under FedBN | `fedbn_akd_ham10000.ipynb`, `fedbn_fedbabu_ham10000.ipynb` |
| §5.4, Figs. 4–5: ISIC 2019 under FedBN | `Fedbabuakd_bn_isic2019.ipynb`, `fedbn_fedbabu_isic2019.ipynb` |
| §5.6, Table 11: BCN archive under FedBN | `fedbn_akd_bcn.ipynb`, `fedbn_fedbabu_bcn.ipynb` |
| §5.7, Table 8: membership-inference audit | `mia_audit_fedbn_akd.ipynb`, `mia_audit_fedavg_akd.ipynb` |

---

## Main results

Both methods use the same backbone, FedBN aggregation and data partitions, and differ only in personalization. Values are means over 3 clients × 3 values of α × 3 seeds (27 paired client models), on the shared global test set.

| Dataset | Metric | FedBABU | FedBABU-AKD |
|---|---|---|---|
| HAM10000 | Balanced accuracy | 0.663 | **0.710** (p < 0.001) |
| HAM10000 | Macro-F1 | 0.639 | **0.654** (p = 0.006) |
| HAM10000 | ECE ↓ | 0.162 | **0.088** (p < 0.001) |
| BCN archive | Balanced accuracy | 0.564 | **0.605** |
| BCN archive | Macro-F1 | 0.538 | **0.561** |

p-values: two-sided Wilcoxon signed-rank test on paired client models, Holm-corrected. See the paper for macro-precision, AUROC, AUPRC, per-class results and the local-validation trade-off.

---

## Experimental setup

| Setting | Value |
|---|---|
| Datasets | HAM10000 (7 classes), ISIC 2019 (8 classes), BCN archive of ISIC 2019 |
| Clients | 3 |
| Non-IID partitioning | Class-wise Dirichlet, α ∈ {0.1, 0.3, 0.5} |
| Global test set | Stratified 20% held out before partitioning, never used for training |
| Local split | 85% train / 15% validation per client |
| Seeds | 42, 123, 456 |
| Backbone | EfficientNet-B0, ImageNet weights, 224 × 224 input |
| Federated training | 20 rounds, 2 local epochs, AdamW, lr 1e-4, batch size 64 |
| Head warm-up | 1 epoch, AdamW, lr 2e-4 |
| Joint fine-tuning | 2 epochs; backbone lr 5e-5, head lr 2e-4; cosine annealing to 1e-5 |
| Distillation | T = 3.0, τ_conf = 0.15, weight cap 0.4, minimum trust 0.2 |
| Hardware | One NVIDIA A100 (40 GB) GPU, about 83 GB of system RAM |

The large RAM requirement comes from keeping a persistent model for every client, so that each client's local BN statistics carry over between rounds.

### Evaluation
- **Main metric:** balanced accuracy. **Secondary metric:** Macro-F1. Accuracy is reported for reference.
- **Also reported:** macro precision, macro AUROC and AUPRC (one-vs-rest), expected calibration error, and per-class confusion matrices.
- **Statistical tests:** Wilcoxon signed-rank with Holm correction, Kruskal–Wallis and Mann–Whitney U across α, paired bootstrap (B = 1000), and Cochran's Q and McNemar tests between clients.
- **Privacy:** loss-threshold membership-inference attack on the shared round-20 backbone, comparing FedAvg and FedBN. We report attack AUC and TPR at 1% FPR.

---

## Data

The datasets are public and are **not** redistributed here.

- **HAM10000:** https://doi.org/10.7910/DVN/DBW86T
- **ISIC 2019:** https://challenge.isic-archive.com/data/#2019
- **BCN archive:** the images in ISIC 2019 that come from the Hospital Clínic de Barcelona (BCN20000). They are selected from ISIC 2019 inside the BCN notebooks.

Download the data and set the dataset paths at the top of each notebook.

---

## Requirements

```
python >= 3.9
torch
torchvision
numpy
pandas
scikit-learn
scipy
matplotlib
seaborn
```

```bash
pip install torch torchvision numpy pandas scikit-learn scipy matplotlib seaborn
```

---

## Reproducing the results

1. Download the datasets and set the paths in the notebooks.
2. Run a training notebook, for example `Notebooks/fedbn_akd_ham10000.ipynb`. Each notebook loops over α ∈ {0.1, 0.3, 0.5} and the seeds {42, 123, 456}. It writes per-run outputs to `Results_Experiments/<experiment>/checkpoints/`, and writes tables and figures to `results/` and `figures/`.
3. To compare the two methods, run the matching baseline notebook, for example `fedbn_fedbabu_ham10000.ipynb`.
4. For the privacy audit, run `mia_audit_fedbn_akd.ipynb` and `mia_audit_fedavg_akd.ipynb` after the federated checkpoints have been produced.

**Model weights.** The trained checkpoints (`*.pt`) are not included because of GitHub's file size limits. Running the notebooks regenerates them. The saved `splits.npz` files reproduce the exact client partitions.

---

## License

This code is provided for review purposes only. A license will be added upon publication.
