from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix

from src.train import run_training


def plot_confusion(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str], out_file: Path) -> None:
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes)
    plt.xlabel("Predicted Cell Type")
    plt.ylabel("True Cell Type")
    plt.title("PyTorch CellTypeMLP Confusion Matrix")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(out_file, dpi=150)
    plt.close()


def save_top_input_genes(model, feature_names: list[str], out_file: Path, top_k: int = 20) -> None:
    """Rank input genes by L2 norm of first-layer weights as a quick attribution proxy."""
    first_linear = None
    for module in model.net:
        if hasattr(module, "weight") and module.weight.ndim == 2:
            first_linear = module
            break

    if first_linear is None:
        return

    # weights shape: (hidden_dim, input_dim) -> norm across hidden units per gene
    weights = first_linear.weight.detach().cpu().numpy()
    gene_scores = np.linalg.norm(weights, axis=0)

    df = pd.DataFrame({"gene": feature_names, "weight_norm": gene_scores})
    df = df.sort_values("weight_norm", ascending=False).head(top_k)
    df.to_csv(out_file, index=False)


def main() -> None:
    results = run_training()
    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_confusion(
        results["y_test"],
        results["mlp_preds"],
        results["classes"],
        out_dir / "confusion_matrix.png",
    )
    save_top_input_genes(
        results["model"],
        results["feature_names"],
        out_dir / "top_genes.csv",
    )
    print("Saved confusion matrix and top genes to outputs/")


if __name__ == "__main__":
    main()
