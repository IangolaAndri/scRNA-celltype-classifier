# Single-Cell Cell-Type Classifier (Scanpy + PyTorch)

An end-to-end machine learning pipeline for preprocessing single-cell RNA-seq data (PBMC) and classifying immune cell types using a `PyTorch` neural network (`CellTypeMLP`) compared against a `Scikit-learn` `LogisticRegression` baseline.

## Local Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Run Pipeline

```bash
python -m src.evaluate
```

Outputs are written to `outputs/`:
- `pbmc_umap.png` — UMAP overview of cell clusters
- `metrics_comparison.csv` — Accuracy and Macro F1 comparison (Logistic Regression vs. PyTorch MLP)
- `confusion_matrix.png` — Cell-type prediction breakdown
- `top_genes.csv` — Top-weighted input features from the first linear layer
- `best_celltype_mlp.pt` — Saved PyTorch model checkpoint

## Results 
Across 528 held-out PBMC test cells spanning 8 immune cell types, regularized LogisticRegression outperformed PyTorch CellTypeMLP on both overall accuracy and Macro F1.
Model Benchmark (outputs/metrics_comparison.csv)

| Model | Test Accuracy | Test Macro F1 |
| --- | --- | --- |
| LogisticRegression (Baseline) | 0.9186 (91.86%) | 0.8627 |
| PyTorch CellTypeMLP | 0.8958 (89.58%) | 0.6992 |

## Key Takeaways
- Why Macro F1 matters: Both models achieve ~90–92% overall accuracy, but LogisticRegression leads CellTypeMLP by +0.1635 in Macro F1, showing stronger generalization across smaller or closely related immune populations without class-imbalance tuning.

- Per-class behavior (outputs/confusion_matrix.png): CellTypeMLP performs strongly on abundant and distinct populations (B cells: F1 0.979, recall 69/69; CD4 T cells: F1 0.951, 224/229; CD14+ Monocytes: F1 0.908, 94/96; NK cells: F1 0.882, 30/31), while errors concentrate in rare classes (Dendritic cells: 0/7, F1 0.000; Megakaryocytes: 1/3, F1 0.500) and transcriptionally adjacent states (CD8 T cells misclassified as CD4 T cells [18] or NK cells [7], and FCGR3A+ Monocytes misclassified as CD14+ Monocytes [12]).

- Top-weighted genes (outputs/top_genes.csv): The highest first-layer weight norms highlight canonical PBMC immune markers, including B-cell markers (CD79A, CD79B, MS4A1, TCL1A), cytotoxic T/NK genes (NKG7, CCL5, GZMK, GZMA, CST7, CTSW), MHC Class II antigen-presentation genes (HLA-DRB1, HLA-DPB1, HLA-DPA1, HLA-DQA1, HLA-DQB1, HLA-DMB), and monocyte/T-cell markers (FCGR3A, LGALS2, IL32).
