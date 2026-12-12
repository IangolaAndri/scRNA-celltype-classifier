# Single-Cell Cell-Type Classifier (Scanpy + PyTorch)

An end-to-end machine learning pipeline for preprocessing single-cell RNA-seq data (PBMC) and classifying immune cell types using a `PyTorch` neural network (`CellTypeMLP`) compared against a `Scikit-learn` `LogisticRegression` baseline.

## Local Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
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
