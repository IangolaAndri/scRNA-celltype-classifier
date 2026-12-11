from pathlib import Path
import numpy as np
import pandas as pd
import scanpy as sc
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_and_prepare_data(
    n_top_genes: int = 2000,
    test_size: float = 0.2,
    random_state: int = 42,
):
    """Load PBMC dataset, apply QC and HVG selection, and return leak-free splits."""
    # Load processed PBMC 3k dataset from Scanpy
    adata = sc.datasets.pbmc3k_processed()

    # Ensure we have a clean cell-type label column
    label_col = "louvain" if "louvain" in adata.obs.columns else adata.obs.columns[0]
    labels_raw = adata.obs[label_col].astype(str)

    # Filter out any ultra-rare classes with fewer than 5 cells so stratified split works
    vc = labels_raw.value_counts()
    valid_classes = vc[vc >= 5].index
    keep_mask = labels_raw.isin(valid_classes).values
    adata = adata[keep_mask].copy()
    labels_raw = labels_raw[keep_mask]

    # Select top highly variable genes (HVGs) using Scanpy
    sc.pp.highly_variable_genes(
        adata,
        n_top_genes=min(n_top_genes, adata.n_vars),
        flavor="seurat_v3" if adata.X.min() >= 0 and float(np.max(adata.X)).is_integer() else "cell_ranger",
        subset=True,
    )

    # Convert sparse matrix to dense float32 array for tabular ML/DL models
    X = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
    X = X.astype(np.float32)

    # Encode string cell labels into integer class IDs (0 .. C-1)
    classes = sorted(labels_raw.unique())
    label_to_idx = {c: i for i, c in enumerate(classes)}
    y = labels_raw.map(label_to_idx).to_numpy(dtype=np.int64)

    # Stratified train/test split preserves class proportions in both sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    # Fit scaler ONLY on training features, then transform both train and test
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train).astype(np.float32)
    X_test_scaled = scaler.transform(X_test).astype(np.float32)

    feature_names = list(adata.var_names)

    return {
        "X_train": X_train_scaled,
        "X_test": X_test_scaled,
        "y_train": y_train,
        "y_test": y_test,
        "classes": classes,
        "feature_names": feature_names,
        "adata": adata,
    }


def save_qc_summary(adata, output_dir: Path) -> None:
    """Save a simple UMAP visualization colored by cell cluster."""
    output_dir.mkdir(parents=True, exist_ok=True)
    if "X_umap" not in adata.obsm:
        sc.pp.pca(adata, n_comps=30)
        sc.pp.neighbors(adata, n_pcs=20)
        sc.tl.umap(adata)

    label_col = "louvain" if "louvain" in adata.obs.columns else adata.obs.columns[0]
    sc.pl.umap(adata, color=label_col, show=False)
    import matplotlib.pyplot as plt

    plt.tight_layout()
    plt.savefig(output_dir / "pbmc_umap.png", dpi=150)
    plt.close()
