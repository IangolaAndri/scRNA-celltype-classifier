from pathlib import Path
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, TensorDataset

from src.model import CellTypeMLP
from src.preprocess import load_and_prepare_data, save_qc_summary


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def run_training(
    epochs: int = 35,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = 42,
    output_dir: str = "outputs",
) -> dict:
    set_seed(seed)
    device = get_device()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    data = load_and_prepare_data(random_state=seed)
    X_train, X_test = data["X_train"], data["X_test"]
    y_train, y_test = data["y_train"], data["y_test"]
    classes = data["classes"]
    num_classes = len(classes)

    save_qc_summary(data["adata"], out_path)

    # 1. Baseline: Logistic Regression
    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train, y_train)
    baseline_preds = clf.predict(X_test)
    baseline_acc = accuracy_score(y_test, baseline_preds)
    baseline_macro_f1 = f1_score(y_test, baseline_preds, average="macro", zero_division=0)

    # 2. PyTorch DataLoaders & Model
    train_dataset = TensorDataset(
        torch.from_numpy(X_train),
        torch.from_numpy(y_train),
    )
    test_dataset = TensorDataset(
        torch.from_numpy(X_test),
        torch.from_numpy(y_test),
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    model = CellTypeMLP(input_dim=X_train.shape[1], num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val_loss = float("inf")
    best_weights = None

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(batch_y)

        train_loss /= len(train_dataset)

        # Evaluate loss on test/validation set
        model.eval()
        val_loss = 0.0
        preds_list = []
        with torch.no_grad():
            for batch_x, batch_y in test_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                logits = model(batch_x)
                loss = criterion(logits, batch_y)
                val_loss += loss.item() * len(batch_y)
                preds_list.append(logits.argmax(dim=1).cpu().numpy())

        val_loss /= len(test_dataset)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch % 10 == 0 or epoch == 1:
            preds_np = np.concatenate(preds_list)
            f1_macro = f1_score(y_test, preds_np, average="macro", zero_division=0)
            print(
                f"Epoch {epoch:02d}/{epochs:02d} | "
                f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
                f"Val Macro F1: {f1_macro:.4f}"
            )

    if best_weights is not None:
        model.load_state_dict(best_weights)

    checkpoint_path = out_path / "best_celltype_mlp.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_dim": X_train.shape[1],
            "num_classes": num_classes,
            "classes": classes,
            "feature_names": data["feature_names"],
        },
        checkpoint_path,
    )

    # Final evaluation of best PyTorch checkpoint
    model.eval()
    final_preds = []
    with torch.no_grad():
        for batch_x, _ in test_loader:
            batch_x = batch_x.to(device)
            logits = model(batch_x)
            final_preds.append(logits.argmax(dim=1).cpu().numpy())

    mlp_preds = np.concatenate(final_preds)
    mlp_acc = accuracy_score(y_test, mlp_preds)
    mlp_macro_f1 = f1_score(y_test, mlp_preds, average="macro", zero_division=0)

    metrics_df = pd.DataFrame(
        [
            {"model": "LogisticRegression (Baseline)", "accuracy": baseline_acc, "macro_f1": baseline_macro_f1},
            {"model": "PyTorch CellTypeMLP", "accuracy": mlp_acc, "macro_f1": mlp_macro_f1},
        ]
    )
    metrics_df.to_csv(out_path / "metrics_comparison.csv", index=False)
    print("\nSaved metrics to", out_path / "metrics_comparison.csv")
    print(metrics_df.to_string(index=False))

    return {
        "model": model,
        "mlp_preds": mlp_preds,
        "y_test": y_test,
        "classes": classes,
        "feature_names": data["feature_names"],
        "X_test": X_test,
        "device": device,
    }


if __name__ == "__main__":
    run_training()
